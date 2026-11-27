"""
Follow the predicted cutlery on the running conveyor with the Delta X S - no picking.
To check the tracker's projection (position, timing, rotation) before picking.

Start the tracker first (other terminal):
  cd ~/robot-tracker-test && .venv/bin/python live.py --source 0
Then:
  python3 belt_follow.py

Setup is the same as belt_pick.py (pick height + Y belt edge jogging, conveyor speed).
Then for each object:
  1. robot waits FOLLOW_MM above the pick height at the upstream edge of its reach,
     already turned to the object's W
  2. when the predicted object gets there, one straight G01 along the belt at belt speed
     to the downstream edge of the reach (it crosses the pick line X = 0 at t_pick)
  3. back to the upstream edge at the belt middle, W0
If the object is already further along, the robot jumps ahead of it and starts from there.
Ctrl-C stops: conveyor stop, gripper open, robot home.

Calibrating the pick line (camera vs robot X0):
  python3 belt_follow.py --calibrate
Use a slow belt (the belt coasts a little when it stops). For each object the robot waits
over X0 at the object's Y and W and stops the belt at t_pick, then comes down near the belt.
Jog X until the fingers are centred over the object (+ / - 10 mm, ] / [ 1 mm), Enter.
After a few objects, s saves the averaged correction into the tracker's pick distance
(the page's pick line, belt_pick and belt_follow all use it).
"""
import json
import sys
import time
import urllib.request

import belt_pick as bp
import controller as ctl

# ---------------- settings ----------------
FOLLOW_MM = 50.0          # follow this far above the pick height
LATE_S = 0.05             # this late at the start point counts as late
CAL_ABOVE_MM = 10.0       # calibration: fingers this far above the pick height while jogging
SETTINGS_URL = bp.PICK_URL.rsplit("/", 1)[0] + "/settings"
# ------------------------------------------


class Follower(bp.Picker):
    @property
    def hover_z(self):
        return min(bp.START_Z, self.pick_z + FOLLOW_MM)

    def measure_close(self):
        pass   # nothing is gripped here

    def move(self, x, y, w, feed, z=None):
        z = self.hover_z if z is None else z
        ok, _ = self.c.robot_cmd(f"G01 X{x:.2f} Y{y:.2f} Z{z:.2f} W{w:.1f} F{feed:.1f}")
        self.c.pos, self.c.at_home, self.w = (x, y, z), False, w
        return ok

    def wait_pose(self):
        x_in, _ = self.reach_x(bp.MIDDLE_Y)
        self.move(x_in, bp.MIDDLE_Y, 0.0, ctl.FEED)

    def follow(self, pick, speed):
        reach = ctl.XY_MAX - bp.REACH_MARGIN_MM
        y = max(-reach, min(reach, self.robot_y(pick["y_mm"])))
        w = self.target_w(pick)
        x_in, x_out = self.reach_x(y)
        t_pick = pick["t_pick"]

        def x_at(t):
            return bp.PICK_X + bp.X_DIR * speed * (t - t_pick)

        def t_at(x):
            return t_pick + (x - bp.PICK_X) / (bp.X_DIR * speed)

        angle = "-" if pick.get("angle_deg") is None else f"{pick['angle_deg']:.0f}"
        print(f"id {pick['id']}: y {pick['y_mm']:.0f} mm -> Y{y:.1f}, angle {angle} -> W{w:.0f}, "
              f"belt {speed:.0f} mm/s, pick line in {t_pick - time.time():.2f} s")

        start = x_in
        while True:
            ahead = x_at(time.time() + bp.CATCH_S)
            if bp.X_DIR * (ahead - start) > 0:
                start = ahead
            if bp.X_DIR * (start - x_out) >= 0:
                print("  past the reach, skipped")
                return
            self.move(start, y, w, ctl.FEED)
            t_pick, speed = bp.refresh(pick, t_pick, speed)
            if time.time() <= t_at(start) + LATE_S:
                break
            print(f"  late by {time.time() - t_at(start):.2f} s at X{start:.0f}, jumping ahead")

        while time.time() < t_at(start):
            time.sleep(bp.POLL_S)
            t_pick, speed = bp.refresh(pick, t_pick, speed)
        t0 = time.time()
        self.move(x_out, y, w, speed)
        took = time.time() - t0
        expected = abs(x_out - start) / speed
        print(f"  followed X{start:.0f} -> X{x_out:.0f}: took {took:.2f} s, belt needs {expected:.2f} s")
        self.wait_pose()

    def run(self):
        done = set()
        print("Waiting for cutlery. Ctrl-C stops.")
        self.wait_pose()
        while True:
            pick, speed = bp.next_pick(done)
            if pick is None:
                time.sleep(bp.POLL_S)
                continue
            done.add(pick["id"])
            self.follow(pick, speed)


    def calibrate(self):
        """Stop the belt with the predicted object at the pick line, jog X onto the real one."""
        done, found = set(), []
        reach = ctl.XY_MAX - bp.REACH_MARGIN_MM
        while True:
            self.move(bp.PICK_X, bp.MIDDLE_Y, 0.0, ctl.FEED)
            print("Waiting for cutlery. Ctrl-C stops.")
            pick, speed = bp.next_pick(done)
            while pick is None:
                time.sleep(bp.POLL_S)
                pick, speed = bp.next_pick(done)
            done.add(pick["id"])
            y = max(-reach, min(reach, self.robot_y(pick["y_mm"])))
            w = self.target_w(pick)
            print(f"id {pick['id']}: Y{y:.1f} W{w:.0f}, belt {speed:.0f} mm/s, pick line in {pick['t_pick'] - time.time():.2f} s")
            self.move(bp.PICK_X, y, w, ctl.FEED)
            t_pick = pick["t_pick"]
            while time.time() < t_pick:
                time.sleep(0.002)
                if t_pick - time.time() > 0.2:
                    t_pick, speed = bp.refresh(pick, t_pick, speed)
            self.c.conv.set(0)
            print(f"  belt stopped {time.time() - t_pick:+.3f} s from t_pick")
            self.move(bp.PICK_X, y, w, ctl.FEED, self.pick_z + CAL_ABOVE_MM)
            x = jog_x(bp.PICK_X, lambda v: self.move(v, y, w, ctl.FEED, self.pick_z + CAL_ABOVE_MM),
                      (reach ** 2 - y ** 2) ** 0.5)
            self.move(x, y, w, ctl.FEED)
            found.append((bp.PICK_X - x) / bp.X_DIR)
            print(f"  object was {found[-1]:+.1f} mm along the belt from the predicted spot")
            mean = sum(found) / len(found)
            print(f"  {len(found)} object(s): {', '.join(f'{d:+.1f}' for d in found)} mm, mean {mean:+.1f} mm")
            print("Enter = next object, s = save the mean to the tracker, q = quit without saving")
            key = wait_key("\n\rsq")
            if key == "q":
                return
            if key == "s":
                save_pick_correction(mean)
                return
            self.c.conv.set(self.belt_pct)


def jog_x(x, send, limit):
    print("Jog X onto the object: + / - 10 mm, ] / [ 1 mm (+ = +X), Enter = done")
    while True:
        key = wait_key("+-][\n\r")
        if key in "\n\r":
            print(f"  -> X{x:.1f}")
            return x
        step = {"+": bp.JOG_MM, "-": -bp.JOG_MM, "]": bp.FINE_MM, "[": -bp.FINE_MM}[key]
        new = min(limit, max(-limit, x + step))
        if new == x:
            print(f"  limit X{x:.1f}")
            continue
        x = new
        send(x)
        print(f"  X{x:.1f}")


def wait_key(allowed):
    while True:
        key = bp.read_key()
        if key in allowed:
            return key


def save_pick_correction(mm):
    data = bp.fetch()
    if not data or data.get("pick_distance_mm") is None:
        print(f"! tracker not answering (or too old) - add {mm:+.1f} mm to the pick distance on the page yourself")
        return
    old = data["pick_distance_mm"]
    new = round(old + mm, 1)
    req = urllib.request.Request(SETTINGS_URL, data=json.dumps({"pick_distance_mm": new}).encode(),
                                 headers={"Content-Type": "application/json"}, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=2) as r:
            json.load(r)
    except (OSError, ValueError) as e:
        print(f"! saving failed ({e}) - set the pick distance on the page to {new:.1f} mm yourself")
        return
    print(f"Pick distance {old:.1f} -> {new:.1f} mm (saved in the tracker's settings.json)")


def main():
    calibrating = "--calibrate" in sys.argv[1:]
    if bp.fetch() is None:
        print(f"! tracker not answering at {bp.PICK_URL} - start live.py first")
    att = ctl.choose_attachment()
    if isinstance(att, ctl.StepperGripper):
        input("Make sure the gripper is fully OPEN, then press Enter ...")
    conv = ctl.Conveyor()
    robot = ctl.find_devices(att, conv)
    c = ctl.Controller(robot, att, conv)
    f = Follower(c)
    try:
        f.setup()
        if calibrating:
            print("Calibration: use a slow belt speed.")
        f.belt_pct = ctl.choose_conveyor_speed()
        conv.set(f.belt_pct)
        f.calibrate() if calibrating else f.run()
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
