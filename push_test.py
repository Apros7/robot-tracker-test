"""Safe push-off-the-edge test script (keeps closed gripper 10 mm / 1 cm ABOVE the belt!).

Run on robot-heidemann-test while live.py is running:
    python3 push_test.py              # interactive (asks conveyor speed %, skips start check)
    python3 push_test.py --speed 70   # start immediately at 70% conveyor speed
    python3 push_test.py --above 12   # override clearance above belt in mm (min 5 mm)

How it works:
  - Keeps the pneumatic gripper CLOSED at W = 0 deg (flat 16 mm finger face facing +-Y) -> zero open/close or wrist-turn delay!
  - Never goes lower than PUSH_ABOVE_MM (default 10 mm = 1 cm) above the belt's calibrated surface across the entire sweep.
  - For each detected object (using big-item prioritization and < 40x20 mm filter):
      1. Chooses the NEARER belt edge (+Y or -Y).
      2. Moves to hover (55 mm above belt) on the inward side of the object (BEHIND_MM = 45 mm inward).
      3. Dives to PUSH_ABOVE_MM (10 mm above belt), matching belt speed (E = belt_speed).
      4. Sweeps diagonally off the nearer edge at F2200 A18000 while tracking downstream (+X = speed * sweep_s).
      5. Lifts back to hover height on the way to the next object.
"""
from __future__ import annotations

import argparse
import math
import signal
import time

import belt_pick as bp
import controller as ctl
import robot_calibration as rc

PUSH_ABOVE_MM = 10.0       # 1 cm above belt surface (safety floor: never touch belt!)
PUSH_MIN_ABOVE_MM = 5.0    # hard safety minimum clearance above belt
PUSH_HOVER_MM = 55.0       # hover height above belt before diving behind object
BEHIND_MM = 45.0           # start sweep this far inward (toward belt center) of the object's Y
PUSH_EDGE_Y_MM = 275.0     # push all the way out to +-275 mm (belt edge)
PUSH_FEED = 2200.0         # sideways push sweep speed (mm/s)
PUSH_ACCEL = 18000         # crisp sweep acceleration (mm/s^2)
PUSH_JERK = 850000         # fast jerk ramp
PUSH_DIVE_FEED = 1800.0
PUSH_DIVE_ACCEL = 16000
PUSH_DIVE_S = 0.135        # ~45 mm drop + X track at F1800 A16000
PUSH_SWEEP_FIXED_S = 0.11  # accel/decel overhead for sweep duration estimate
PUSH_SWEEP_MM_S = 2000.0
PUSH_INSIDE_MM = 25.0


def plan_push_sweep(cal: rc.RobotCal, x_down: float, y_mm: float, speed: float, above_mm: float = PUSH_ABOVE_MM):
    """Pure geometry for one safe sweep: returns dict with start_xyz, end_xyz, hover_xyz, sweep_s, edge_side.
    Returns None if outside workspace."""
    above_mm = max(PUSH_MIN_ABOVE_MM, float(above_mm))
    x0_r, y0_r = cal.to_robot(x_down, y_mm)
    # Push toward the NEARER belt edge (+Y or -Y)
    edge_side = 1.0 if y0_r >= 0.0 else -1.0
    # Start BEHIND_MM inward of the object (clamped safely inside workspace)
    y_start_r = y0_r - edge_side * BEHIND_MM
    y_end_r = edge_side * PUSH_EDGE_Y_MM
    # Ensure at least 70 mm of sweep stroke
    if abs(y_end_r - y_start_r) < 70.0:
        y_start_r = y_end_r - edge_side * 70.0

    # Safe push Z = max belt height along the sweep + above_mm (NEVER dips below above_mm anywhere!)
    z_belt_start = cal.z_at(x0_r, y_start_r)
    z_belt_end = cal.z_at(x0_r, y_end_r)
    z_push = min(ctl.HOME_POS[2], max(z_belt_start, z_belt_end) + above_mm)
    z_hover = min(ctl.HOME_POS[2], z_push + (PUSH_HOVER_MM - above_mm))

    # Estimate sweep duration so X tracks the moving object downstream during the sideways push!
    dy = abs(y_end_r - y_start_r)
    sweep_s = min(PUSH_SWEEP_FIXED_S + dy / PUSH_SWEEP_MM_S, 2.0 * math.sqrt(dy / PUSH_ACCEL) + 0.015)
    x_end_belt = x_down + speed * sweep_s
    x_end_r, _ = cal.to_robot(x_end_belt, y_mm)

    # Pull end X slightly toward 0 if circle narrows at +-275 mm
    while not ctl.reachable(x_end_r, y_end_r, z_push) and abs(x_end_r) > 0.0:
        x_end_r = math.copysign(max(0.0, abs(x_end_r) - 2.0), x_end_r)

    start_xyz = (float(x0_r), float(y_start_r), float(z_push))
    end_xyz = (float(x_end_r), float(y_end_r), float(z_push))
    hover_xyz = (float(x0_r), float(y_start_r), float(z_hover))
    if not (ctl.reachable(*start_xyz) and ctl.reachable(*end_xyz) and ctl.reachable(*hover_xyz)):
        return None
    return {
        "hover_xyz": hover_xyz,
        "start_xyz": start_xyz,
        "end_xyz": end_xyz,
        "sweep_s": sweep_s,
        "edge_side": edge_side,
        "z_push": z_push,
    }


class Pusher(bp.Picker):
    """Pushes objects off the nearer belt edge using the closed gripper at PUSH_ABOVE_MM above belt."""

    def __init__(self, c, cal, above_mm: float = PUSH_ABOVE_MM):
        super().__init__(c, cal)
        self.above_mm = max(PUSH_MIN_ABOVE_MM, float(above_mm))
        self.hover_mm = PUSH_HOVER_MM
        self.radius = bp.reach_radius(cal)

    def setup_push(self):
        print(f"Homing (push test: CLOSED gripper at +{self.above_mm:.0f} mm above belt, W=0)")
        self.c.start()
        if isinstance(self.c.att, ctl.FingerGripper):
            self.c.att.grab()   # keep fingers CLOSED as a flat 16 mm push paddle!
        self.walls = bp.Walls(self.cal, present=False)
        self.radius = bp.reach_radius(self.cal)

    def wait_pose(self):
        wp = self.wait_point()
        self._restore_accel = True
        self.goto_xyz(*wp, 0.0, bp.WAIT_FEED, slow_turns=False,
                      accel=bp.WAIT_ACCEL, jerk=bp.WAIT_JERK, start_v=bp.STOP_VEL, end_v=bp.STOP_VEL)

    def push_one(self, pick, speed, x_hover):
        t_pick, line = pick["t_pick"], pick["line"]
        y_mm = min(self.cal.belt_width_mm, max(0.0, float(pick["y_mm"])))
        span = self.cal.reach(y_mm, self.radius)
        if span is None or speed <= 0:
            return False
        _, x_out = span

        def t_at(x):
            return t_pick + (x - line) / speed

        def x_at(t):
            return line + speed * (t - t_pick)

        x_down = x_hover + speed * PUSH_DIVE_S
        plan = plan_push_sweep(self.cal, x_down, y_mm, speed, above_mm=self.above_mm)
        if plan is None:
            print(f"id {pick['id']}: push sweep outside reach, skipped")
            return False

        # Hover behind object (inward side) at PUSH_HOVER_MM, W=0 always!
        xh_r, _ = self.cal.to_robot(x_hover, y_mm)
        hover_pos = (float(xh_r), plan["start_xyz"][1], plan["hover_xyz"][2])
        if not ctl.reachable(*hover_pos):
            hover_pos = plan["hover_xyz"]

        t0 = time.time()
        self._restore_accel = True
        self.goto_xyz(*hover_pos, 0.0, bp.APPROACH_FEED, slow_turns=False,
                      accel=bp.APPROACH_ACCEL, jerk=bp.APPROACH_JERK,
                      start_v=bp.STOP_VEL, end_v=bp.STOP_VEL)
        t_pick, speed = bp.refresh(pick, t_pick, speed)
        while time.time() < t_at(x_hover):
            time.sleep(0.002)
            if t_at(x_hover) - time.time() > 0.15:
                t_pick, speed = bp.refresh(pick, t_pick, speed)

        # Recompute live x_down & sweep right as object arrives
        now_dive = time.time()
        x_down_live = x_at(now_dive + PUSH_DIVE_S)
        plan = plan_push_sweep(self.cal, x_down_live, y_mm, speed, above_mm=self.above_mm)
        if plan is None:
            print(f"id {pick['id']}: live push sweep outside reach, skipped")
            return False

        belt_f = speed * self.cal.scale
        t_d0 = time.time()
        self._restore_accel = True
        self.goto_xyz(*plan["start_xyz"], 0.0, PUSH_DIVE_FEED, slow_turns=False,
                      accel=PUSH_DIVE_ACCEL, jerk=PUSH_JERK,
                      start_v=bp.STOP_VEL, end_v=min(belt_f, 400.0))
        dive_s = time.time() - t_d0

        # High-speed diagonal push off the nearer edge at Z = belt + above_mm!
        t_p0 = time.time()
        self._restore_accel = True
        self.goto_xyz(*plan["end_xyz"], 0.0, PUSH_FEED, slow_turns=False,
                      accel=PUSH_ACCEL, jerk=PUSH_JERK,
                      start_v=min(belt_f, 400.0), end_v=bp.STOP_VEL)
        push_s = time.time() - t_p0

        # Lift straight back to hover height at edge so return move never drags across belt!
        ex, ey, ez = plan["end_xyz"]
        lift_z = min(ctl.HOME_POS[2], ez + (PUSH_HOVER_MM - self.above_mm))
        if ctl.reachable(ex, ey, lift_z):
            self._restore_accel = True
            self.goto_xyz(ex, ey, lift_z, 0.0, bp.APPROACH_FEED, slow_turns=False,
                          accel=bp.APPROACH_ACCEL, jerk=bp.APPROACH_JERK,
                          start_v=bp.STOP_VEL, end_v=bp.STOP_VEL)

        total_s = time.time() - t0
        side_str = "+Y" if plan["edge_side"] > 0 else "-Y"
        print(f"PUSH id {pick['id']} (area {pick.get('area_mm2', 0):.0f} mm²): y {y_mm:.0f} -> {side_str} edge "
              f"@ Z{plan['z_push']:.0f} (+{self.above_mm:.0f}mm) | dive {dive_s:.2f}s + push {push_s:.2f}s = {total_s:.2f}s")
        return True

    def run_push(self):
        done = set()
        print(f"Push test ready (+{self.above_mm:.0f} mm above belt). Ctrl-C stops.")
        self.wait_pose()
        waiting = True
        while True:
            pick, speed, x = self.choose(done)
            if pick is None:
                if not waiting:
                    self.wait_pose()
                    waiting = True
                time.sleep(bp.POLL_S)
                continue
            done.add(pick["id"])
            waiting = False
            self.push_one(pick, speed, x)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--speed", type=int, default=None, help="conveyor speed %% (asks if omitted)")
    ap.add_argument("--above", type=float, default=PUSH_ABOVE_MM, help="mm above belt surface (default 10 mm)")
    args = ap.parse_args()

    signal.signal(signal.SIGINT, signal.default_int_handler)
    status = bp.fetch()
    if status is None:
        print(f"! tracker not answering at {bp.PICK_URL} - start live.py first")
    cal = bp.load_cal(status)
    # Connect directly with PneumaticGripper (no interactive prompt when --speed is passed)
    att = ctl.PneumaticGripper()
    conv = ctl.Conveyor()
    robot = ctl.find_devices(att, conv)
    c = ctl.Controller(robot, att, conv)
    c.reference()

    def shutdown():
        for name, stop in (("conveyor stop", lambda: conv.set(0)), ("attachment off", att.off), ("home", c.home)):
            try:
                stop()
            except Exception as e:
                print(f"  ! {name} failed: {e}")
        att.close()
        robot.close()
        if conv.ser:
            conv.ser.close()
        print("Bye.")

    p = Pusher(c, cal, above_mm=args.above)
    try:
        p.setup_push()
        spd = args.speed if args.speed is not None else ctl.choose_conveyor_speed()
        c.conv.set(spd)
        p.run_push()
    except KeyboardInterrupt:
        pass
    except RuntimeError as e:
        print(f"! stopped: {e}")
    finally:
        shutdown()


if __name__ == "__main__":
    main()
