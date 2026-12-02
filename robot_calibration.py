"""Robot calibration: where the belt is in robot coordinates.

The tracker gives positions in belt mm: x along the travel direction (from the camera's
calibration), y across the belt from the y = 0 belt edge. The robot needs X, Y, Z and W.
The robot's pick line is robot X = 0, a line straight across the belt. `RobotCal` holds the
mapping, saved in robot_cal.json, and is built (`calibrate`) from:

- the pick line's belt x (`line_mm`): the page's "Measure point" on a spot in the camera view,
  plus the distance measured along the belt from that spot to the pick line (downstream +).
- three fingertip touches on the pick line, tips just touching the belt: the outer edge, the
  inner edge and the middle. They are also the start check: belt_pick.py / belt_follow.py visit
  the two edges at every start. After a finger swap they redo the height on the middle touch and
  move all heights by the difference (`shift_z`).

The mapping:
- robot X = DOWNSTREAM_X * `scale` * (x - line_mm). `scale` = ALONG_SCALE robot units per belt
  mm, because this Delta X S's X/Y units are short (measured, see ALONG_SCALE). The touches are
  all at X = 0, so they can't measure a turn: the belt is assumed to run exactly along robot X.
- robot Y: linear in y through the two edge touches. Which edge is y = 0 is fixed by ACROSS_Y.
- Z (belt surface, tips touching): a parabola in y through the three touches, so a belt
  tilted or crowned across is handled. Along the belt it is assumed flat.
- W: `w_sign` * tracker angle + `w_offset` (`fit_w`, from `belt_follow.py --calibrate`).

`python3 robot_calibration.py` asks for the values (no robot needed: jog with
`python3 controller.py` or Delta X Software and type the positions). Pure functions and
`RobotCal` need only numpy, so the tests run without the robot or pyserial.
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
CAL_FILE = ROOT / "robot_cal.json"
BELT_WIDTH_MM = 221.0        # default belt width (the first belt, ruler) for robot_cal.json files without belt_width_mm
# Robot X units per real mm along the belt, the default for new calibrations. 2026-10-24, before a
# G28: tape 540 units for 560 mm (0.964), a 200-unit jog 208 mm (0.962). After the G28: a 220-unit
# X jog measured about 224 mm (0.982, direction of the 4 mm unconfirmed). The measurements disagree.
ALONG_SCALE = 0.982
DOWNSTREAM_X = -1.0          # belt +x (travel) runs toward robot -X (2026-10-24 tape touches)
ACROSS_Y = -1.0              # belt +y runs toward robot -Y: the edge at the larger robot Y is y = 0 (2026-10-24)
SCALE_WARN = 0.04            # edge-to-edge scale further than this from ALONG_SCALE: check the touches
LINE_X_WARN_MM = 3.0         # a touch further than this from robot X 0 is not on the pick line
MIN_W_SPREAD_DEG = 20.0      # angles closer together than this can't tell the W sign


def wrap_w(deg: float) -> float:
    """Same grip orientation (the gripper is symmetric over 180), kept within -90..+90."""
    while deg > 90.0:
        deg -= 180.0
    while deg < -90.0:
        deg += 180.0
    return deg


def fit_w(angles, ws, current_sign: float = 1.0) -> tuple[float, float, float]:
    """(w_sign, w_offset in degrees, rms error in degrees) with W = wrap_w(sign * angle + offset).

    Angles and W are lines, so they are compared over 180 degrees. When the angles are within
    MIN_W_SPREAD_DEG of each other the sign can't be told: `current_sign` is kept."""
    angles, ws = np.asarray(angles, float), np.asarray(ws, float)
    if len(angles) == 0:
        raise ValueError("no angles")
    spread = max(abs(wrap_w(a - b)) for a in angles for b in angles)
    signs = (1.0, -1.0) if spread >= MIN_W_SPREAD_DEG else (current_sign,)
    best = None
    for sign in signs:
        d = np.radians(2 * (ws - sign * angles))
        offset = wrap_w(math.degrees(math.atan2(np.mean(np.sin(d)), np.mean(np.cos(d)))) / 2)
        errors = [wrap_w(w - sign * a - offset) for a, w in zip(angles, ws)]
        rms = math.sqrt(sum(e * e for e in errors) / len(errors))
        if best is None or rms < best[2]:
            best = (sign, offset, rms)
    return best


class RobotCal:
    """Belt mm <-> robot coordinates. Robot X, Y, Z in robot units (about mm, see ALONG_SCALE),
    W in degrees.

    line_mm: belt x of the pick line (robot X 0). y_edges: robot Y at belt y 0 and y
    belt_width_mm (per rig, the width material can lie on). z_profile: [(belt y, robot Z)] of the three touches (belt surface).
    touches: {"name", "robot": [X, Y, Z]} as touched, outer edge first."""

    def __init__(self, line_mm: float, y_edges, z_profile, scale: float = ALONG_SCALE,
                 w_sign: float = 1.0, w_offset: float = 0.0, drop=None, camera_cal_id: str | None = None,
                 made: str | None = None, touches=(), report=None, downstream_x: float = DOWNSTREAM_X,
                 belt_width_mm: float = BELT_WIDTH_MM):
        self.line_mm = float(line_mm)
        self.y_edges = [float(v) for v in y_edges]
        self.z_profile = [(float(y), float(z)) for y, z in z_profile]
        self.scale = float(scale)                     # robot X units per belt mm along the belt
        self.downstream_x = 1.0 if float(downstream_x) >= 0 else -1.0
        self.belt_width_mm = float(belt_width_mm)     # belt y runs 0..this; y_edges are at both ends
        self.w_sign, self.w_offset = float(w_sign), float(w_offset)
        self.drop = None if drop is None else [float(v) for v in drop]   # robot [X, Y] or [X, Y, Z]
        self.camera_cal_id = camera_cal_id
        self.made = made
        self.touches = [dict(t) for t in touches]
        self.report = report or {}

    def to_robot(self, x_mm: float, y_mm: float) -> np.ndarray:
        """Robot (X, Y) of belt mm (x, y)."""
        y0, y1 = self.y_edges
        return np.array([self.downstream_x * self.scale * (x_mm - self.line_mm),
                         y0 + (y1 - y0) * y_mm / self.belt_width_mm])

    def to_belt(self, x: float, y: float) -> np.ndarray:
        """Belt mm (x, y) of robot (X, Y)."""
        y0, y1 = self.y_edges
        return np.array([self.line_mm + x / (self.downstream_x * self.scale), (y - y0) / (y1 - y0) * self.belt_width_mm])

    def z_at(self, x: float, y: float) -> float:
        """Belt surface (robot Z, fingertips touching) at robot (X, Y): the parabola through the
        touches, at the belt y of Y clamped to the belt. Flat along the belt."""
        yb = min(self.belt_width_mm, max(0.0, float(self.to_belt(x, y)[1])))
        pts = self.z_profile
        return float(sum(z * math.prod((yb - yj) / (yi - yj) for j, (yj, _) in enumerate(pts) if j != i)
                         for i, (yi, z) in enumerate(pts)))

    def reach(self, y_mm: float, radius: float) -> tuple[float, float] | None:
        """Belt x where a point at belt y enters and leaves the circle of `radius` robot units
        around robot X0 Y0 (upstream, downstream), or None if that belt line misses the circle."""
        y = float(self.to_robot(self.line_mm, y_mm)[1])
        if abs(y) > radius:
            return None
        half = math.sqrt(radius * radius - y * y) / self.scale
        return self.line_mm - half, self.line_mm + half

    def w_for(self, angle_deg: float) -> float:
        """Robot W for a tracker angle in degrees."""
        return wrap_w(self.w_sign * angle_deg + self.w_offset)

    def edges(self) -> list[tuple[str, list[float]]]:
        """(name, robot [X, Y, Z]) of the edge touches, outer first: the start check visits these."""
        return [(t["name"], t["robot"]) for t in self.touches if "edge" in t["name"]]

    def middle(self) -> list[float]:
        """Robot [X, Y, Z] of the middle touch (matches 'middle' or 'middle (...)'; falls back to belt middle at X=0)."""
        for t in self.touches:
            if t["name"] == "middle" or t["name"].startswith("middle "):
                return t["robot"]
        x, y = self.to_robot(self.line_mm, self.belt_width_mm / 2)
        return [float(x), float(y), self.z_at(float(x), float(y))]

    def shift_z(self, dz: float) -> None:
        """Move the belt surface and every touch dz robot units up (new fingers of another length)."""
        self.z_profile = [(y, z + dz) for y, z in self.z_profile]
        for t in self.touches:
            t["robot"] = [t["robot"][0], t["robot"][1], t["robot"][2] + dz]

    def to_dict(self) -> dict:
        return {"made": self.made, "camera_cal_id": self.camera_cal_id, "line_mm": self.line_mm,
                "y_edges": self.y_edges, "z_profile": self.z_profile, "scale": self.scale,
                "downstream_x": self.downstream_x, "belt_width_mm": self.belt_width_mm,
                "w_sign": self.w_sign, "w_offset": self.w_offset, "drop": self.drop,
                "touches": self.touches, "report": self.report}

    @classmethod
    def from_dict(cls, d: dict) -> "RobotCal":
        return cls(d["line_mm"], d["y_edges"], d["z_profile"], d.get("scale", ALONG_SCALE),
                   d.get("w_sign", 1.0), d.get("w_offset", 0.0), d.get("drop"), d.get("camera_cal_id"),
                   d.get("made"), d.get("touches", ()), d.get("report"),
                   d.get("downstream_x", DOWNSTREAM_X), d.get("belt_width_mm", BELT_WIDTH_MM))

    def save(self, path: Path | None = None) -> None:
        Path(path or CAL_FILE).write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: Path | None = None) -> "RobotCal | None":
        """The saved calibration, or None if there is none or it is the old tape-measure format."""
        path = Path(path or CAL_FILE)
        if not path.exists():
            return None
        d = json.loads(path.read_text(encoding="utf-8"))
        return cls.from_dict(d) if "line_mm" in d else None


def calibrate(cam_x_mm: float, distance_mm: float, outer, inner, middle, drop,
              camera_cal_id: str | None = None, w=(1.0, 0.0),
              downstream_x: float = DOWNSTREAM_X, across_y: float = ACROSS_Y,
              belt_width_mm: float = BELT_WIDTH_MM) -> RobotCal:
    """RobotCal from the pick-line calibration.

    cam_x_mm: belt x of the measured spot in the camera view; distance_mm: from it along the belt
    to the pick line, downstream +. outer / inner / middle: robot (X, Y, Z) on the pick line,
    tips touching the belt. drop: robot (X, Y, Z) where it lets go. w: (sign, offset) kept from
    the old file (belt_follow.py --calibrate sets it). belt_width_mm: the rig's belt width, the edge
    touches are at belt y 0 and this."""
    outer, inner, middle = (list(map(float, p)) for p in (outer, inner, middle))
    named = [("outer edge", outer), ("inner edge", inner), ("middle", middle)]
    # y = 0 is the edge further along robot -across_y
    e0, e1 = sorted((outer, inner), key=lambda p: -across_y * p[1], reverse=True)
    if abs(e1[1] - e0[1]) < 20:
        raise ValueError("the two edge touches are less than 20 mm apart in robot Y")
    width = float(belt_width_mm)
    y_mid = (middle[1] - e0[1]) / (e1[1] - e0[1]) * width
    if not 20 < y_mid < width - 20:
        raise ValueError(f"the middle touch is at belt y {y_mid:.0f} mm, not between the edges")
    cal = RobotCal(cam_x_mm + distance_mm, [e0[1], e1[1]],
                   [(0.0, e0[2]), (y_mid, middle[2]), (width, e1[2])],
                   ALONG_SCALE, w[0], w[1], drop, camera_cal_id, time.strftime("%Y-%m-%d %H:%M:%S"),
                   [{"name": n, "robot": p} for n, p in named], downstream_x=downstream_x,
                   belt_width_mm=width)
    across = abs(e1[1] - e0[1]) / width
    cal.report = {
        "line_mm": round(cal.line_mm, 1),
        "touch_x": [round(p[0], 1) for _, p in named],
        "across_scale": round(across, 4),
        "y0_edge": "outer" if e0 is outer else "inner",
        "middle_y_mm": round(y_mid, 1),
        "z_across_mm": round(e1[2] - e0[2], 1),                       # far edge minus y = 0 edge
        "crown_mm": round(middle[2] - (e0[2] + (e1[2] - e0[2]) * y_mid / width), 1),
    }
    return cal


# ---------------- interactive calibration (no robot connection) ----------------

def ask_float(prompt: str) -> float:
    while True:
        text = input(prompt).strip().replace(",", ".")
        try:
            return float(text)
        except ValueError:
            print("  ? type a number")


def ask_xyz(prompt: str) -> list[float]:
    while True:
        parts = input(prompt).replace(",", " ").split()
        try:
            if len(parts) == 3:
                return [float(v) for v in parts]
        except ValueError:
            pass
        print("  ? type X Y Z, for example  0 110 -835")


def ask_yes(prompt: str, default: bool = True) -> bool:
    text = input(f"{prompt} [{'Y/n' if default else 'y/N'}] ").strip().lower()
    return default if not text else text.startswith("y")


def fetch_json(url: str):
    import urllib.request
    try:
        with urllib.request.urlopen(url, timeout=1) as r:
            return json.load(r)
    except (OSError, ValueError):
        return None


def print_report(cal: RobotCal, radius: float, pick_line_mm: float | None) -> None:
    r = cal.report
    print("\nResult")
    print(f"  pick line (robot X 0) at belt x {r['line_mm']:.1f} mm")
    if pick_line_mm is not None and abs(pick_line_mm - cal.line_mm) > 1:
        print(f"  the page's pick line is at belt x {pick_line_mm:.1f}: set the zero point on your measured spot and"
              f" the pick distance to the measured distance if the page's countdown should be the robot's")
    for name, x in zip(("outer", "inner", "middle"), r["touch_x"]):
        if abs(x) > LINE_X_WARN_MM:
            print(f"  ! {name} touch at X {x:.1f}: not on the pick line X 0")
    flag = "   ! check the edge touches" if abs(r["across_scale"] - ALONG_SCALE) > SCALE_WARN else ""
    print(f"  edge to edge {r['across_scale']:.3f} robot units per mm (along the belt {ALONG_SCALE}){flag}")
    print(f"  y = 0 is the {r['y0_edge']} edge; the middle touch is at y {r['middle_y_mm']:.0f} mm")
    print(f"  belt height: far edge {r['z_across_mm']:+.1f} mm against the y = 0 edge, middle {r['crown_mm']:+.1f} mm off the straight line")
    for y in (0.0, cal.belt_width_mm / 2, cal.belt_width_mm):
        span = cal.reach(y, radius)
        print(f"  reach at y {y:3.0f} mm: " + ("none" if span is None else f"belt x {span[0]:.0f} .. {span[1]:.0f} ({span[1] - span[0]:.0f} mm)"))


def main() -> None:
    import belt_pick as bp

    base = bp.PICK_URL.rsplit("/", 1)[0]
    status = bp.fetch()
    if status is None:
        raise SystemExit(f"! tracker not answering at {bp.PICK_URL} - start live.py first")
    old = json.loads(CAL_FILE.read_text(encoding="utf-8")) if CAL_FILE.exists() else {}
    print("Robot calibration on the pick line (robot X 0). Belt stopped, camera calibrated on the page.\n"
          "Jog with python3 controller.py (or Delta X Software) and note X Y Z; this script doesn't move the robot.")
    input("On the page press 'Measure point' and click a spot you can measure from (a mark on the belt). Enter ...")
    click = fetch_json(base + "/point")
    while not click:
        input("  no point measured yet - click one on the page, then Enter ...")
        click = fetch_json(base + "/point")
    print(f"  spot at belt x {click['x_mm']:.1f}, y {click['y_mm']:.1f} mm")
    distance = ask_float("Distance along the belt from that spot to the pick line X 0 (mm, + = pick line downstream): ")
    print("On the pick line (X 0), fingertips just touching the belt:")
    outer = ask_xyz("  outer edge   X Y Z: ")
    inner = ask_xyz("  inner edge   X Y Z: ")
    middle = ask_xyz("  belt middle  X Y Z: ")
    drop = ask_xyz("Drop spot (where it lets go)  X Y Z: ")
    cal = calibrate(click["x_mm"], distance, outer, inner, middle, drop, status.get("camera_cal_id"),
                    (old.get("w_sign", 1.0), old.get("w_offset", 0.0)),
                    old.get("downstream_x", DOWNSTREAM_X), belt_width_mm=old.get("belt_width_mm", BELT_WIDTH_MM))
    print_report(cal, bp.reach_radius(cal), status.get("pick_line_mm"))
    if ask_yes(f"\nSave to {CAL_FILE.name}?"):
        cal.save()
        print(f"Saved. W: sign {cal.w_sign:+.0f}, offset {cal.w_offset:.1f} deg (kept; belt_follow.py --calibrate sets it)")


if __name__ == "__main__":
    main()
