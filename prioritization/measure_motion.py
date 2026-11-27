"""Measure the robot for the planner: where it can reach at the pick height, and how fast it moves.

Run on the rig, from this folder, with the system python3 (it has pyserial):
    python3 measure_motion.py            # reach, then timing
    python3 measure_motion.py --reach    # only the reach
    python3 measure_motion.py --timing   # only the timing

The conveyor is never started. Keep the belt clear and stopped. Where the belt is
(robot X, Y and the pick height Z) comes from the root's robot_cal.json
(robot_calibration.py). Without it, you jog the pick height at the robot centre
once and the belt is taken as centred under the robot.

1. Gripper: times a close (from PRECLOSE, as belt_pick.py does) and a release.
2. Reach: for each direction around the robot centre (every --step degrees), the
   robot goes to START_R mm out at CLEARANCE_MM above the pick height. You jog it
   outward SLOWLY (+ / - 10 mm, ] / [ 2 mm) until an arm is near its limit or
   something is in the way, then Enter records that radius; s skips the direction
   (for example when it points into the frame). If the robot refuses a move, the
   last accepted radius is offered. controller.XY_MAX is not applied here, so you
   can see past it, up to R_CAP.
3. Timing: at hover height over the belt centre line, straight moves of several
   lengths along and across the belt at controller.FEED, timed from send to Ok,
   plus vertical moves. planner.fit_motion turns them into acceleration and
   per-command time.

Everything goes to robot_motion.json, merged with what is already there; planner.py,
prioritize.py and belt_pick.py (this folder) read it.
"""

from __future__ import annotations

import argparse
import json
import math
import time

import numpy as np

import belt_pick as bp
import controller as ctl
import planner

START_R = 100.0      # mm out from the centre where each direction starts
CLEARANCE_MM = 10.0  # above the pick height while jogging the reach
HOVER_MM = 40.0      # timing moves this far above the pick height (belt_pick HOVER_MM)
JOG_FEED = 60.0      # mm/s while jogging the reach: slow on purpose
R_CAP = 420.0        # never jog further out than this
JOG_STEPS = {"+": 10.0, "-": -10.0, "]": 2.0, "[": -2.0}
TIMING_MM = (10, 25, 50, 100, 200, 300)
TIMING_Z_MM = (10, 25, 40)
REPEATS = 3


class Belt:
    """Pick height and belt centre line, from robot_cal.json or a single jogged height."""

    def __init__(self, plane: dict, frame: planner.Frame, source: str):
        self.plane, self.frame, self.source = plane, frame, source

    def z_at(self, x: float, y: float) -> float:
        p = self.plane
        return min(ctl.HOME_POS[2], p["z0"] + p["dzdx"] * (x - p["x0"]) + p["dzdy"] * (y - p["y0"]))

    def centre_point(self) -> np.ndarray:
        """Robot XY of the point on the belt centre line nearest the robot centre."""
        p0 = self.frame.to_robot(0.0, planner.reach_mod.BELT_WIDTH_MM / 2)
        t = planner.travel_of(self.frame)
        return p0 - t * float(p0 @ t)

    @classmethod
    def find(cls, c) -> "Belt":
        if planner.ROBOT_CAL_FILE.exists():
            d = json.loads(planner.ROBOT_CAL_FILE.read_text())
            return cls(d["plane"], planner.Frame.from_robot_cal(d), f"../{planner.ROBOT_CAL_FILE.name} ({d.get('made')})")
        print(f"No {planner.ROBOT_CAL_FILE}: jog the pick height at the robot centre (fingertips ~1 mm above the belt).")
        c.lift()
        move(c, 0.0, 0.0, bp.START_Z, ctl.FEED)
        if isinstance(c.att, ctl.FingerGripper):
            c.att.close_to(bp.JOG_CLOSE)
        z = bp.jog("Pick height (+ = down)", bp.START_Z, ctl.Z_MIN, bp.START_Z, lambda v: move(c, 0.0, 0.0, v, ctl.FEED), -1)
        half = planner.reach_mod.BELT_WIDTH_MM / 2
        frame = planner.Frame.from_belt_pick(0.0, -half, 1.0)  # centred belt; x origin doesn't matter here
        return cls({"z0": z, "dzdx": 0.0, "dzdy": 0.0, "x0": 0.0, "y0": 0.0}, frame, "jogged height, belt assumed centred")


def save(updates: dict) -> None:
    data = planner.load_calibration() or {}
    data.update(updates)
    data["date"] = time.strftime("%Y-%m-%d %H:%M")
    planner.CALIBRATION_FILE.write_text(json.dumps(data, indent=2))
    print(f"saved to {planner.CALIBRATION_FILE}")


def move(c, x, y, z, feed, w=0.0):
    """G01 and wait for Ok. True only if the robot accepted it without complaint."""
    ok, lines = c.robot_cmd(f"G01 X{x:.2f} Y{y:.2f} Z{z:.2f} W{w:.1f} F{feed:.1f}")
    for line in lines:
        print(f"  robot: {line}")
    if ok:
        c.pos, c.at_home = (x, y, z), False
    return ok and not lines


def gripper(c) -> dict:
    att = c.att
    if not isinstance(att, ctl.FingerGripper):
        return {}
    closes, releases = [], []
    for _ in range(REPEATS):
        if bp.PRECLOSE:
            att.close_to(bp.PRECLOSE)
        t0 = time.time()
        att.grab()
        closes.append(time.time() - t0)
        t0 = time.time()
        att.release()
        releases.append(time.time() - t0)
    out = {"close_s": sum(closes) / REPEATS, "release_s": sum(releases) / REPEATS}
    print(f"  gripper close {out['close_s']:.2f} s, release {out['release_s']:.2f} s (mean of {REPEATS})")
    return out


def reach(c, belt: Belt, step_deg: float) -> list[tuple[float, float]]:
    found = []
    print(f"\nReach, {CLEARANCE_MM:.0f} mm above the pick height. Jog SLOWLY; watch the arms and the frame.")
    print("+ / - 10 mm, ] / [ 2 mm, Enter = this is the limit, s = skip this direction")

    def go(r, ux, uy, feed):
        x, y = r * ux, r * uy
        return move(c, x, y, belt.z_at(x, y) + CLEARANCE_MM, feed)

    angle = 0.0
    c.lift()
    while angle < 360.0 - 1e-6:
        ux, uy = math.cos(math.radians(angle)), math.sin(math.radians(angle))
        r = START_R
        if not go(r, ux, uy, ctl.FEED):
            print(f"  {angle:.0f} deg: can't even reach {START_R:.0f} mm, skipped")
            angle += step_deg
            continue
        print(f"direction {angle:.0f} deg (X{ux:+.2f} Y{uy:+.2f}), at {r:.0f} mm")
        while True:
            key = bp.read_key()
            if key in ("\n", "\r"):
                found.append((angle, r))
                print(f"  -> {r:.0f} mm")
                break
            if key == "s":
                print("  skipped")
                break
            if key not in JOG_STEPS:
                continue
            new = min(R_CAP, max(START_R, r + JOG_STEPS[key]))
            if new == r:
                print(f"  limit {r:.0f} mm")
                continue
            if go(new, ux, uy, JOG_FEED):
                r = new
                print(f"  {r:.0f} mm")
            else:
                print(f"  robot refused {new:.0f} mm; Enter records {r:.0f} mm")
                go(r, ux, uy, JOG_FEED)
        go(START_R, ux, uy, JOG_FEED)
        angle += step_deg
    return found


def timing(c, belt: Belt) -> dict:
    mx, my = belt.centre_point()
    along = planner.travel_of(belt.frame)
    across = np.array([-along[1], along[0]])
    z = belt.z_at(mx, my) + HOVER_MM
    limit = ctl.XY_MAX - bp.REACH_MARGIN_MM
    samples = []
    print(f"\nTiming at Z{z:.1f} over the belt centre line at X{mx:.0f} Y{my:.0f}, F{ctl.FEED}")
    for name, u in (("along", along), ("across", across)):
        for d in TIMING_MM:
            a, b = np.array([mx, my]) - u * d / 2, np.array([mx, my]) + u * d / 2
            if max(np.hypot(*a), np.hypot(*b)) > limit:
                print(f"  {name} {d} mm: outside the software reach, skipped")
                continue
            move(c, a[0], a[1], z, ctl.FEED)
            for _ in range(REPEATS):
                for target in (b, a):
                    t0 = time.time()
                    move(c, target[0], target[1], z, ctl.FEED)
                    samples.append((d, time.time() - t0))
            times = [t for _, t in samples[-2 * REPEATS:]]
            print(f"  {name:6s} {d:3d} mm: {min(times):.3f}..{max(times):.3f} s")
    move(c, mx, my, z, ctl.FEED)
    for dz in TIMING_Z_MM:
        for _ in range(REPEATS):
            for zz in (z - dz, z):
                t0 = time.time()
                move(c, mx, my, zz, ctl.FEED)
                samples.append((dz, time.time() - t0))
        print(f"  Z {dz} mm: {sum(t for _, t in samples[-2 * REPEATS:]) / (2 * REPEATS):.3f} s average")
    accel, per_cmd = planner.fit_motion(samples, ctl.FEED)
    model = planner.Motion(v_max=ctl.FEED, accel=accel, per_cmd_s=per_cmd)
    worst = max(abs(model.move_s(d) - t) for d, t in samples)
    print(f"  fit: accel {accel:.0f} mm/s^2, {per_cmd * 1000:.0f} ms per command, worst miss {worst * 1000:.0f} ms")
    return {"v_max": ctl.FEED, "accel": accel, "per_cmd_s": per_cmd, "worst_miss_s": worst, "moves": samples}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--reach", action="store_true", help="only measure the reach")
    parser.add_argument("--timing", action="store_true", help="only measure the timing (and the gripper)")
    parser.add_argument("--step", type=float, default=30.0, help="degrees between reach directions")
    args = parser.parse_args()
    do_reach = args.reach or not args.timing
    do_timing = args.timing or not args.reach

    att = ctl.choose_attachment()
    if isinstance(att, ctl.StepperGripper):
        input("Make sure the gripper is fully OPEN, then press Enter ...")
    conv = ctl.Conveyor()
    robot = ctl.find_devices(att, conv)
    c = ctl.Controller(robot, att, conv)
    try:
        print("Homing")
        c.start()
        belt = Belt.find(c)
        print(f"belt from {belt.source}")
        if do_timing:
            save(gripper(c))
        if do_reach:
            input("\nReach next. Belt stopped and clear? Enter to start ...")
            save({"reach_clearance_mm": CLEARANCE_MM, "reach_polar": reach(c, belt, args.step), "belt_source": belt.source})
        if do_timing:
            input("\nTiming next: the robot moves at full feed over the belt. Clear? Enter to start ...")
            save(timing(c, belt))
    except KeyboardInterrupt:
        pass
    finally:
        for name, stop in (("conveyor stop", lambda: conv.set(0)), ("attachment off", att.off), ("home", c.home)):
            try:
                stop()
            except Exception as e:
                print(f"  ! {name} failed: {e}")
        robot.close()
        if att.ser:
            att.ser.close()
        if conv.ser and conv.ser is not att.ser:
            conv.ser.close()
        print("Bye.")


if __name__ == "__main__":
    main()
