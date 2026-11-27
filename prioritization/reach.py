"""Where on the belt the robot can pick: its reach, in the tracker's belt millimetres.

The robot is limited to a circle of XY_MAX - REACH_MARGIN_MM around its centre
(software limit in robot-controller). Robot X runs along the belt (X_DIR = -1:
the belt carries objects toward -X) and robot X = PICK_X is the tracker's pick
line. Robot Y = edge_y + y_sign * y_mm, where edge_y is the belt's y = 0 edge,
jogged at every start of belt_pick.py and not saved anywhere.

Nothing here talks to the robot or the belt. Constants are read from the
robot-controller files copied into this folder, as text, so this never imports serial code.

    python prioritization/reach.py                     # assumed belt edge, see below
    python prioritization/reach.py --edge-y -200.5 --y-sign 1 --speed 300 --close-s 0.6
"""

from __future__ import annotations

import argparse
import ast
import json
import math
import urllib.request
from pathlib import Path

ROBOT_DIR = Path(__file__).resolve().parent  # copies of the robot-controller files live here
BELT_WIDTH_MM = 221.0  # measured with a ruler on 2026-10-24
STATS_URL = "http://127.0.0.1:8770/stats"


def constants(path: Path, names: set[str]) -> dict:
    """Top-level NAME = literal assignments from a Python file, without importing it."""
    found = {}
    for node in ast.parse(path.read_text()).body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            name = node.targets[0].id
            if name in names:
                try:
                    found[name] = ast.literal_eval(node.value)
                except ValueError:
                    pass
    return found


def robot_settings() -> dict:
    pick = constants(ROBOT_DIR / "belt_pick.py", {"PICK_X", "MIDDLE_Y", "X_DIR", "REACH_MARGIN_MM", "PICK_INSIDE_MM",
                                                   "DESCEND_S", "CLOSE_EXTRA_S"})
    ctl = constants(ROBOT_DIR / "controller.py", {"XY_MAX"})
    return {**pick, **ctl}


def pick_line_mm(default: float | None = None) -> float:
    """The tracker's pick line (belt x of robot X = PICK_X), from the running tracker."""
    try:
        with urllib.request.urlopen(STATS_URL, timeout=1) as r:
            return float(json.load(r)["pick_line_mm"])
    except (OSError, ValueError, KeyError, TypeError):
        if default is None:
            raise SystemExit("tracker not answering; pass --pick-line")
        return default


class Reach:
    """The robot's reach mapped onto the belt."""

    def __init__(self, pick_line: float, edge_y: float, y_sign: float, settings: dict | None = None):
        s = settings or robot_settings()
        self.pick_line, self.edge_y, self.y_sign = pick_line, edge_y, y_sign
        self.pick_x, self.x_dir = s["PICK_X"], s["X_DIR"]
        self.radius = s["XY_MAX"] - s["REACH_MARGIN_MM"]
        self.inside = s["PICK_INSIDE_MM"]
        self.follow_extra = s["DESCEND_S"] + s["CLOSE_EXTRA_S"]

    def robot_y(self, y_mm: float) -> float:
        return self.edge_y + self.y_sign * y_mm

    def belt_x(self, robot_x: float) -> float:
        return self.pick_line + (robot_x - self.pick_x) / self.x_dir

    def window(self, y_mm: float) -> tuple[float, float] | None:
        """Belt x range (upstream, downstream) the robot can reach at this y, or None."""
        y = self.robot_y(y_mm)
        if abs(y) >= self.radius:
            return None
        half = math.sqrt(self.radius ** 2 - y ** 2)
        a, b = self.belt_x(-half), self.belt_x(half)
        return min(a, b), max(a, b)

    def pick_window(self, y_mm: float, speed: float, close_s: float) -> tuple[float, float] | None:
        """Belt x range where belt_pick.py can start a pick at this y.

        It waits PICK_INSIDE_MM inside the upstream edge, and from the start it
        follows the object for DESCEND_S + close time + CLOSE_EXTRA_S, which has
        to end inside the downstream edge.
        """
        w = self.window(y_mm)
        if w is None:
            return None
        start, end = w[0] + self.inside, w[1] - speed * (close_s + self.follow_extra)
        return (start, end) if end > start else None


def main() -> None:
    s = robot_settings()
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--pick-line", type=float, help="belt x of the pick line (default: ask the tracker)")
    parser.add_argument("--edge-y", type=float, help="robot Y of the belt's y = 0 edge, as belt_pick.py prints it")
    parser.add_argument("--y-sign", type=float, choices=(1.0, -1.0), default=1.0, help="+1 if robot Y grows with belt y")
    parser.add_argument("--speed", type=float, default=300.0, help="belt mm/s")
    parser.add_argument("--close-s", type=float, default=0.5, help="gripper close time belt_pick.py measured")
    args = parser.parse_args()
    assumed = args.edge_y is None
    edge_y = s["MIDDLE_Y"] - args.y_sign * BELT_WIDTH_MM / 2 if assumed else args.edge_y
    reach = Reach(pick_line_mm(args.pick_line), edge_y, args.y_sign, s)
    print(f"reach radius {reach.radius:.0f} mm around robot centre = belt x {reach.pick_line:.0f}; "
          f"belt y = 0 at robot Y {edge_y:.1f}" + (" (belt centred on the robot at MIDDLE_Y; which edge is y = 0 comes from --y-sign)" if assumed else ""))
    print(f"belt {args.speed:.0f} mm/s, gripper close {args.close_s:.2f} s\n")
    print(f"{'y_mm':>5} {'robot Y':>8} {'reach x (belt mm)':>20} {'long':>6} {'in reach':>9} {'pick start x':>16} {'long':>6}")
    for y_mm in range(0, int(BELT_WIDTH_MM) + 1, 20):
        w = reach.window(y_mm)
        p = reach.pick_window(y_mm, args.speed, args.close_s)
        reach_txt = "-" if w is None else f"{w[0]:7.0f} .. {w[1]:5.0f}  {w[1] - w[0]:6.0f} {(w[1] - w[0]) / args.speed:8.2f}s"
        pick_txt = "  none" if p is None else f"{p[0]:7.0f} .. {p[1]:5.0f}  {p[1] - p[0]:6.0f}"
        print(f"{y_mm:5d} {reach.robot_y(y_mm):8.1f} {reach_txt:>37} {pick_txt}")


if __name__ == "__main__":
    main()
