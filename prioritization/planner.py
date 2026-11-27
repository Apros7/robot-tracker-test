"""Can the robot pick this object in time? Belt-to-robot mapping, reach and pick timing.

Belt frame: the tracker's mm. x runs with travel, y across from the belt's y = 0 edge.
Robot frame: Delta X S mm. (0, 0) is the robot centre, and the reach is measured
around it, so the belt can sit anywhere under the robot.

`Frame` maps belt -> robot as a rotation (or mirror) plus an offset, the same
model as the root's robot_calibration.RobotCal (to_robot = rot @ [x, y] + offset).
`default_frame` reads the root's robot_cal.json when it exists (its "rot" and
"offset"); otherwise it builds the frame from belt_pick.py's settings
(`Frame.from_belt_pick`: robot centred on the belt, X parallel to it).
`plan_pick` also takes a RobotCal itself: anything with `to_robot(x, y)` and a
travel direction (`travel()` here, `along` on RobotCal).

`plan_pick` finds the earliest moment the robot, free at some time and place, can
be over a moving object, come down while following it, close, and lift, with all
of it inside the reach. Then it adds the move to the drop and the release. Robot
moves are timed as straight lines with a trapezoid speed profile, plus a fixed
cost per command, because robot_cmd waits for the robot's Ok after every move.

Measured reach and timings come from robot_motion.json (written by
measure_motion.py on the robot). Without it, the guesses in `Motion` and
`Sequence` are used.
Nothing here talks to the robot or the belt.

    python3 planner.py                      # cycle-time breakdown, current vs fast sequence
    python3 planner.py --x 200 --y 60 --speed 300 --robot-x 0 --robot-y 150 --free-in 0.4
"""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np

import reach as reach_mod

HERE = Path(__file__).resolve().parent
FRAME_FILE = HERE / "robot_frame.json"          # a Frame.fit result, if one was made here
ROBOT_CAL_FILE = HERE.parent / "robot_cal.json"  # the root's RobotCal (read only)
CALIBRATION_FILE = HERE / "robot_motion.json"    # reach + timings from measure_motion.py


@dataclass
class Frame:
    """robot_xy = A @ belt_xy + b."""

    A: np.ndarray
    b: np.ndarray

    def to_robot(self, x_mm: float, y_mm: float) -> np.ndarray:
        return self.A @ np.array([x_mm, y_mm], float) + self.b

    def to_belt(self, X: float, Y: float) -> np.ndarray:
        return np.linalg.solve(self.A, np.array([X, Y], float) - self.b)

    def travel(self) -> np.ndarray:
        """Unit vector in robot XY that the belt moves along."""
        return self.A @ np.array([1.0, 0.0])

    @classmethod
    def from_belt_pick(cls, pick_line: float, edge_y: float, y_sign: float, pick_x: float = 0.0, x_dir: float = -1.0) -> "Frame":
        """belt_pick.py's model: X = pick_x + x_dir (x - pick_line), Y = edge_y + y_sign y."""
        A = np.array([[x_dir, 0.0], [0.0, y_sign]])
        return cls(A, np.array([pick_x - x_dir * pick_line, edge_y]))

    @classmethod
    def fit(cls, belt_pts, robot_pts) -> "Frame":
        """Rotation (or mirror) + offset that best maps belt points onto robot points, no scaling.

        Needs at least two points that are far apart; three or more spread along
        and across the belt show how good the fit is (see `residuals`).
        """
        P, Q = np.asarray(belt_pts, float), np.asarray(robot_pts, float)
        pc, qc = P.mean(0), Q.mean(0)
        u, _, vt = np.linalg.svd((P - pc).T @ (Q - qc))
        A = (u @ vt).T  # orthogonal; a mirror is allowed because the belt frame's handedness is arbitrary
        return cls(A, qc - A @ pc)

    def residuals(self, belt_pts, robot_pts) -> np.ndarray:
        return np.array([np.hypot(*(self.to_robot(*p) - q)) for p, q in zip(belt_pts, robot_pts)])

    def save(self, path: Path = FRAME_FILE) -> None:
        path.write_text(json.dumps({"A": self.A.tolist(), "b": self.b.tolist()}, indent=2))

    @classmethod
    def from_robot_cal(cls, cal) -> "Frame":
        """From a RobotCal, or its robot_cal.json dict / path ("rot", "offset")."""
        if isinstance(cal, (str, Path)):
            cal = json.loads(Path(cal).read_text())
        if isinstance(cal, dict):
            return cls(np.array(cal["rot"], float), np.array(cal["offset"], float))
        return cls(np.asarray(cal.rot, float), np.asarray(cal.offset, float))

    @classmethod
    def load(cls, path: Path = FRAME_FILE) -> "Frame":
        d = json.loads(path.read_text())
        return cls(np.array(d["A"]), np.array(d["b"]))

    def describe(self) -> str:
        t = self.travel()
        angle = math.degrees(math.atan2(t[1], t[0]))
        return f"belt travel -> robot direction {angle:.1f} deg, belt (0, 0) at robot ({self.b[0]:.1f}, {self.b[1]:.1f})"


@dataclass
class Motion:
    """How fast the robot moves and where it can go. Defaults are guesses until measured."""

    v_max: float = 900.0      # mm/s, controller.FEED
    accel: float = 5000.0     # mm/s^2, GUESS: the firmware default isn't set or known
    per_cmd_s: float = 0.02   # serial round trip + planner start per G-code line, GUESS
    radius: float = 290.0     # software limit: XY_MAX - REACH_MARGIN_MM; belt_pick clamps to it
    # Measured reach at the pick height: (direction deg, radius mm) around the robot centre,
    # from robot_calibrate.py. Empty = only the software circle.
    reach_polar: list[tuple[float, float]] = field(default_factory=list)

    def move_s(self, distance: float, v_max: float | None = None) -> float:
        """Straight move from rest to rest: trapezoid (or triangle) profile."""
        v = v_max or self.v_max
        d = abs(distance)
        if d < 1e-9:
            return self.per_cmd_s
        d_ramp = v * v / self.accel
        t = 2 * math.sqrt(d / self.accel) if d < d_ramp else d / v + v / self.accel
        return t + self.per_cmd_s

    def reach_at(self, angle_deg: float) -> float:
        """Usable radius in this direction: measured (interpolated), never past the software limit."""
        if not self.reach_polar:
            return self.radius
        pts = sorted((a % 360, r) for a, r in self.reach_polar)
        a = angle_deg % 360
        # Linear between neighbouring measured directions, wrapping round 360.
        ring = [(pts[-1][0] - 360, pts[-1][1])] + pts + [(pts[0][0] + 360, pts[0][1])]
        for (a0, r0), (a1, r1) in zip(ring, ring[1:]):
            if a0 <= a <= a1:
                measured = r0 if a1 == a0 else r0 + (r1 - r0) * (a - a0) / (a1 - a0)
                return min(self.radius, measured)
        return self.radius

    def inside(self, X: float, Y: float) -> bool:
        r = math.hypot(X, Y)
        if r <= 1e-9:
            return True
        return r <= self.reach_at(math.degrees(math.atan2(Y, X)))


@dataclass
class Sequence:
    """The steps of one pick. The defaults are belt_pick.py as written."""

    hover_mm: float = 40.0      # HOVER_MM: wait this far above the pick height
    descend_s: float = 0.25     # DESCEND_S
    close_s: float = 0.5        # gripper close, measured by belt_pick.py at start (GUESS here)
    close_extra_s: float = 0.3  # CLOSE_EXTRA_S: keep following after the close
    lift_mm: float = 40.0       # lift back to hover height before going anywhere
    release_s: float = 0.3      # gripper opening at the drop, GUESS
    drop_xy: tuple[float, float] | None = (0.0, 150.0)  # DROP_X, DROP_Y; None = no drop move
    drop_above_mm: float = 40.0  # DROP_ABOVE_MM
    wait_xy: tuple[float, float] | None = None  # where to wait when nothing is coming

    def follow_s(self) -> float:
        return self.descend_s + self.close_s + self.close_extra_s


@dataclass
class Plan:
    ok: bool
    reason: str
    t_down: float | None = None        # when the gripper starts coming down on the object (s from now)
    xy_down: np.ndarray | None = None  # robot XY there
    xy_closed: np.ndarray | None = None
    t_lifted: float | None = None      # closed and lifted at xy_closed
    slack_s: float | None = None       # how much later the robot could set off and still make the latest pick
    t_free: float | None = None        # dropped and released, ready for the next object
    xy_free: np.ndarray | None = None  # where the robot is then (the drop)


def travel_of(frame) -> np.ndarray:
    """Belt travel direction in robot XY, for a Frame (travel()) or a RobotCal (along)."""
    t = frame.travel() if callable(getattr(frame, "travel", None)) else frame.along
    return np.asarray(t, float)


def _circle_interval(p0, d, radius: float) -> tuple[float, float] | None:
    """Times t when p0 + d t is inside the circle of `radius` around the robot centre."""
    a = d[0] * d[0] + d[1] * d[1]
    b = 2 * (p0[0] * d[0] + p0[1] * d[1])
    c = p0[0] * p0[0] + p0[1] * p0[1] - radius * radius
    if a < 1e-12:
        return (-math.inf, math.inf) if c <= 0 else None
    disc = b * b - 4 * a * c
    if disc < 0:
        return None
    root = math.sqrt(disc)
    return (-b - root) / (2 * a), (-b + root) / (2 * a)


def plan_pick(frame: Frame, motion: Motion, seq: Sequence, x_mm: float, y_mm: float, speed: float,
              robot_xy, free_in_s: float = 0.0, step_s: float = 0.02, horizon_s: float = 30.0) -> Plan:
    """Earliest pick of an object now at belt (x_mm, y_mm), moving at `speed` mm/s.

    The robot is at `robot_xy` (hover height) and free in `free_in_s` seconds; all
    times are seconds from now. A pick at time t means: the robot is hovering over
    the object at t, comes down while following it (descend_s), keeps following
    while it closes, then lifts straight up. Start and end of the follow have to
    be inside the reach (the follow is a straight line, and the reach is convex
    enough that the points between are inside too).

    The feasible picks form one time interval: inside the reach is an interval
    (the object moves in a straight line), and "robot can be there by t" only
    gets easier with t because the robot is faster than the belt. So: scan the
    stretch inside the software circle in `step_s` steps, then bisect both ends to 1 ms.
    """
    start = (float(robot_xy[0]), float(robot_xy[1]))
    p0 = np.asarray(frame.to_robot(x_mm, y_mm), float)
    d = travel_of(frame) * speed
    follow = seq.follow_s()

    def pos(t):
        return p0[0] + d[0] * t, p0[1] + d[1] * t

    def in_reach(t):
        a, b = pos(t), pos(t + follow)
        return motion.inside(*a) and motion.inside(*b)

    def in_time(t):
        x, y = pos(t)
        return free_in_s + motion.move_s(math.hypot(x - start[0], y - start[1])) <= t

    def ok(t):
        return in_reach(t) and in_time(t)

    def bisect(bad, good):
        while abs(good - bad) > 0.001:
            mid = (bad + good) / 2
            bad, good = (bad, mid) if ok(mid) else (mid, good)
        return good

    span = _circle_interval(p0, d, motion.radius)
    if span is None or span[1] < max(0.0, free_in_s):
        return Plan(False, "outside the reach at this y (or already past it)")
    t0, t1 = max(0.0, free_in_s, span[0]), min(horizon_s, span[1])
    earliest = latest = None
    prev = None
    t = t0
    while t <= t1 + 1e-9:
        if ok(t):
            earliest = t if prev is None else bisect(prev, t)
            break
        prev = t
        t += step_s
    if earliest is None:
        if not any(in_reach(t0 + k * step_s) for k in range(int((t1 - t0) / step_s) + 1)):
            return Plan(False, "outside the reach at this y (or the follow doesn't fit)")
        return Plan(False, "robot can't get there before the object leaves the reach")
    t = earliest
    while t + step_s <= t1 and ok(t + step_s):
        t += step_s
    lo, hi = t, min(t + step_s, t1)
    while hi - lo > 0.001:  # last feasible time
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if ok(mid) else (lo, mid)
    latest = lo
    xy = np.array(pos(earliest))
    closed = np.array(pos(earliest + follow))
    t_lifted = earliest + follow + motion.move_s(seq.lift_mm)
    lx, ly = pos(latest)
    slack = latest - motion.move_s(math.hypot(lx - start[0], ly - start[1])) - free_in_s
    t_free, here = t_lifted, closed
    if seq.drop_xy is not None:
        drop = np.asarray(seq.drop_xy, float)
        t_free += motion.move_s(math.hypot(np.hypot(*(drop - here)), seq.drop_above_mm - seq.lift_mm))
        here = drop
    t_free += seq.release_s
    return Plan(True, "ok", earliest, xy, closed, t_lifted, slack, t_free, here)


def breakdown(motion: Motion, seq: Sequence, from_xy=(0.0, 0.0), wait_after: bool = False) -> list[tuple[str, float]]:
    """Time per step of one pick-and-drop cycle, robot already hovering over the object at `from_xy`."""
    steps = [("descend while following", seq.descend_s), ("gripper close (following)", seq.close_s),
             ("extra follow after close", seq.close_extra_s), ("lift", motion.move_s(seq.lift_mm))]
    here = np.asarray(from_xy, float)
    if seq.drop_xy is not None:
        drop = np.asarray(seq.drop_xy, float)
        steps.append(("move to drop", motion.move_s(math.hypot(np.hypot(*(drop - here)), seq.drop_above_mm - seq.lift_mm))))
        here = drop
    steps.append(("release", seq.release_s))
    if wait_after and seq.wait_xy is not None:
        steps.append(("back to wait pose", motion.move_s(np.hypot(*(np.asarray(seq.wait_xy) - here)))))
    return steps


def fit_motion(samples, v_max: float) -> tuple[float, float]:
    """(accel mm/s^2, per-command s) that best explain timed moves [(distance mm, seconds), ...] at v_max.

    Needs short and long moves: short ones fix the acceleration, the spread fixes the overhead.
    """
    samples = [(float(d), float(t)) for d, t in samples if d > 0]
    best = None
    for accel in np.geomspace(500, 100000, 400):
        m = Motion(v_max=v_max, accel=float(accel), per_cmd_s=0.0)
        pure = np.array([m.move_s(d) for d, _ in samples])
        times = np.array([t for _, t in samples])
        per_cmd = max(0.0, float(np.mean(times - pure)))
        err = float(np.sum((times - pure - per_cmd) ** 2))
        if best is None or err < best[0]:
            best = (err, float(accel), per_cmd)
    return best[1], best[2]


def load_calibration(path: Path = CALIBRATION_FILE) -> dict | None:
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return None


def motion_from(cal: dict | None, **overrides) -> Motion:
    m = Motion()
    if cal:
        m = replace(m, **{k: cal[k] for k in ("v_max", "accel", "per_cmd_s") if cal.get(k) is not None})
        if cal.get("reach_polar"):
            m.reach_polar = [tuple(p) for p in cal["reach_polar"]]
    return replace(m, **overrides)


def sequence_from(cal: dict | None, **overrides) -> Sequence:
    s = Sequence()
    if cal:
        s = replace(s, **{k: cal[k] for k in ("close_s", "release_s") if cal.get(k) is not None})
    return replace(s, **overrides)


def default_frame(pick_line: float, edge_y: float | None, y_sign: float) -> tuple[Frame, str]:
    """robot_cal.json (root) > robot_frame.json (here) > belt_pick.py's settings."""
    if edge_y is None and ROBOT_CAL_FILE.exists():
        return Frame.from_robot_cal(ROBOT_CAL_FILE), f"from ../{ROBOT_CAL_FILE.name}"
    if edge_y is None and FRAME_FILE.exists():
        return Frame.load(), f"from {FRAME_FILE.name}"
    s = reach_mod.robot_settings()
    source = "from belt_pick.py settings"
    if edge_y is None:
        edge_y = s["MIDDLE_Y"] - y_sign * reach_mod.BELT_WIDTH_MM / 2
        source += f" (belt centred on the robot at MIDDLE_Y {s['MIDDLE_Y']:.0f}; y = 0 edge side from --y-sign {y_sign:+.0f})"
    return Frame.from_belt_pick(pick_line, edge_y, y_sign, s["PICK_X"], s["X_DIR"]), source


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--pick-line", type=float, help="belt x of robot X = 0 (default: ask the tracker)")
    parser.add_argument("--edge-y", type=float, help="robot Y of the belt's y = 0 edge")
    parser.add_argument("--y-sign", type=float, choices=(1.0, -1.0), default=1.0)
    parser.add_argument("--speed", type=float, default=300.0, help="belt mm/s")
    parser.add_argument("--accel", type=float, help="robot mm/s^2 (default: calibration, else a guess)")
    parser.add_argument("--close-s", type=float, help="gripper close time (default: calibration, else a guess)")
    parser.add_argument("--x", type=float, help="object belt x now (mm); omit for the cycle breakdown only")
    parser.add_argument("--y", type=float, default=110.0, help="object belt y (mm)")
    parser.add_argument("--robot-x", type=float, help="robot X now (default: the wait pose)")
    parser.add_argument("--robot-y", type=float)
    parser.add_argument("--free-in", type=float, default=0.0, help="robot busy for this many more seconds")
    args = parser.parse_args()

    cal = load_calibration()
    frame, source = default_frame(reach_mod.pick_line_mm(args.pick_line), args.edge_y, args.y_sign)
    motion = motion_from(cal, **({"accel": args.accel} if args.accel else {}))
    s = reach_mod.robot_settings()
    x_in = -s["X_DIR"] * math.sqrt(max(0.0, motion.radius ** 2 - s["MIDDLE_Y"] ** 2))
    wait = (x_in + s["X_DIR"] * s["PICK_INSIDE_MM"], s["MIDDLE_Y"])
    current = sequence_from(cal, wait_xy=wait, **({"close_s": args.close_s} if args.close_s else {}))
    fast = replace(current, hover_mm=10.0, descend_s=0.08, close_s=min(current.close_s, 0.15), close_extra_s=0.0,
                   lift_mm=15.0, release_s=0.08, drop_xy=(0.0, 140.0), drop_above_mm=15.0)  # chute 30 mm past the belt edge
    print(f"frame {source}: {frame.describe()}")
    print(f"calibration: {'from ' + CALIBRATION_FILE.name if cal else 'none, using guesses'}; "
          f"motion v_max {motion.v_max:.0f} mm/s, accel {motion.accel:.0f} mm/s^2, {motion.per_cmd_s * 1000:.0f} ms per command, "
          f"reach {'measured' if motion.reach_polar else 'circle'} r<={motion.radius:.0f} mm; belt {args.speed:.0f} mm/s\n")

    for name, seq, wait_after in (("belt_pick.py as written (always back to wait pose)", current, True),
                                  ("fast (proposal, see README)", fast, False)):
        steps = breakdown(motion, seq, wait_after=wait_after)
        total = sum(t for _, t in steps)
        print(f"{name}: {total:.2f} s per pick once over the object -> at most {60 / total:.0f} picks/min, "
              f"follows {seq.follow_s() * args.speed:.0f} mm of belt")
        for label, t in steps:
            print(f"   {label:28s} {t:5.2f} s")
        print()

    if args.x is not None:
        robot_xy = (args.robot_x, args.robot_y) if args.robot_x is not None else wait
        for name, seq in (("current", current), ("fast", fast)):
            p = plan_pick(frame, motion, seq, args.x, args.y, args.speed, robot_xy, args.free_in)
            if not p.ok:
                print(f"{name}: NO - {p.reason}")
                continue
            belt_x = args.x + args.speed * p.t_down
            print(f"{name}: YES - down at {p.t_down:.2f} s (belt x {belt_x:.0f}, robot X{p.xy_down[0]:.0f} Y{p.xy_down[1]:.0f}), "
                  f"slack {p.slack_s:.2f} s, lifted at {p.t_lifted:.2f} s, dropped and free at {p.t_free:.2f} s")


if __name__ == "__main__":
    main()
