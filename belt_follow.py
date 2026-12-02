"""
Follow the predicted cutlery on the running conveyor with the Delta X S - no picking.
To check the tracker's projection (position, timing, rotation) before picking.

Start the tracker first (other terminal):
  cd ~/robot-tracker-test && .venv/bin/python live.py --source 0
Then:
  python3 belt_follow.py

Needs robot_cal.json (python3 robot_calibration.py). Setup is the same as belt_pick.py
(start check over both belt edges and the belt middle, conveyor speed; no side walls, see
belt_pick.py). Then for each object:
  1. robot waits FOLLOW_MM above the belt at the upstream edge of its reach, already
     turned to the object's W
  2. when the predicted object gets there, one straight G01 along the belt at belt speed
     to the downstream edge of the reach
  3. back to the upstream edge at the belt middle, W0
If the object is already further along, the robot jumps ahead of it and starts from there.
Ctrl-C (or STOP on the touchscreen, robot_stop.py) stops: conveyor stop, gripper open, robot home.

Moving check (after robot_calibration.py):
  python3 belt_follow.py --calibrate
Use a slow belt (the belt coasts a little after it stops, and that counts as error here).
For each object the robot waits over the tracker's pick line at the object's y and W, stops
the belt at t_pick and comes down near the belt. Jog x / y onto the object's centre and w
along it, Enter. It prints where the object really was against the prediction, in belt mm
(dx along, dy across). Those should be within a few mm; if not, redo robot_calibration.py.
s fits W = sign * angle + offset from the objects (two at clearly different angles tell the
sign) and saves it in robot_cal.json.
"""
import signal
import sys
import time

import belt_pick as bp
import controller as ctl
import robot_calibration as rc

# ---------------- settings ----------------
FOLLOW_MM = 50.0          # follow this far above the belt surface
LATE_S = 0.05             # this late at the start point counts as late
CAL_ABOVE_MM = 10.0       # calibration: fingers this far above the belt surface while jogging
# ------------------------------------------


class Follower(bp.Picker):
    hover_mm = FOLLOW_MM

    def measure_close(self):
        pass   # nothing is gripped here

    def wait_pose(self):
        x_in, _ = self.cal.reach(self.cal.belt_width_mm / 2, self.radius)
        self.goto(x_in, self.cal.belt_width_mm / 2, self.hover_mm, 0.0)

    def follow(self, pick, speed):
        w = self.target_w(pick)
        y_mm = self.pick_y(pick, w)   # moved off a wall like belt_pick's grip, None when too close
        if y_mm is None:
            print(f"id {pick['id']}: y {pick['y_mm']:.0f} mm is too close to a wall for the gripper, skipped")
            return
        span = self.cal.reach(y_mm, self.radius)
        if span is None or speed <= 0:
            print(f"id {pick['id']}: y {y_mm:.0f} mm is outside the reach, skipped")
            return
        x_in, x_out = span
        t_pick, line = pick["t_pick"], pick["line"]

        def x_at(t):
            return line + speed * (t - t_pick)

        def t_at(x):
            return t_pick + (x - line) / speed

        angle = "-" if pick.get("angle_deg") is None else f"{pick['angle_deg']:.0f}"
        conf = f", conf {pick['conf']:.2f} over {pick.get('detections', 0)} detections" if "conf" in pick else ""
        print(f"id {pick['id']}: y {pick['y_mm']:.0f} mm{conf}, angle {angle} -> W{w:.0f}, "
              f"belt {speed:.0f} mm/s, pick line in {t_pick - time.time():.2f} s")

        start = x_in
        while True:
            ahead = x_at(time.time() + bp.CATCH_S)
            if ahead > start:
                start = ahead
            if start >= x_out:
                print("  past the reach, skipped")
                return
            self.goto(start, y_mm, self.hover_mm, w)
            t_pick, speed = bp.refresh(pick, t_pick, speed)
            if time.time() <= t_at(start) + LATE_S:
                break
            print(f"  late by {time.time() - t_at(start):.2f} s at belt x {start:.0f}, jumping ahead")

        while time.time() < t_at(start):
            time.sleep(bp.POLL_S)
            t_pick, speed = bp.refresh(pick, t_pick, speed)
        t0 = time.time()
        self.goto(x_out, y_mm, self.hover_mm, w, speed * self.cal.scale)
        took = time.time() - t0
        expected = (x_out - start) / speed
        print(f"  followed belt x {start:.0f} -> {x_out:.0f}: took {took:.2f} s, belt needs {expected:.2f} s")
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
        """Stop the belt with the predicted object at the pick line, jog onto the real one.
        Prints the prediction error in belt mm; s fits and saves W."""
        done, found = set(), []
        line = (bp.fetch() or {}).get("pick_line_mm")
        span = self.cal.reach(self.cal.belt_width_mm / 2, self.radius)
        if line is None or span is None or not span[0] <= line <= span[1]:
            print(f"! the tracker's pick line (belt x {line}) must be inside the reach "
                  f"({span and f'{span[0]:.0f} .. {span[1]:.0f}'}): change the pick distance on the page")
            return
        self.goto(line, self.cal.belt_width_mm / 2, self.hover_mm, 0.0)
        while True:
            print("Waiting for cutlery. Ctrl-C stops.")
            pick, speed = bp.next_pick(done)
            while pick is None:
                time.sleep(bp.POLL_S)
                pick, speed = bp.next_pick(done)
            done.add(pick["id"])
            w = self.target_w(pick)
            line, y_mm = pick["line"], self.pick_y(pick, w)
            if y_mm is None:
                print(f"id {pick['id']}: y {pick['y_mm']:.0f} mm is too close to a wall for the gripper, skipped")
                continue
            print(f"id {pick['id']}: y {y_mm:.0f} mm, W{w:.0f}, belt {speed:.0f} mm/s, "
                  f"pick line in {pick['t_pick'] - time.time():.2f} s")
            self.goto(line, y_mm, self.hover_mm, w)
            t_pick = pick["t_pick"]
            while time.time() < t_pick:
                time.sleep(0.002)
                if t_pick - time.time() > 0.2:
                    t_pick, speed = bp.refresh(pick, t_pick, speed)
            self.c.conv.set(0)
            print(f"  belt stopped {time.time() - t_pick:+.3f} s from t_pick")
            x, y, z = self.above(line, y_mm, CAL_ABOVE_MM)
            pos = {"x": x, "y": y, "z": z, "w": w}
            self.goto_xyz(x, y, z, w)
            print("Jog onto the object's centre (x, y) and along it (w):")
            q = bp.jog_axes(self.c, pos, "xyw", self.walls)
            self.w = q["w"]
            real = self.cal.to_belt(q["x"], q["y"])
            dx, dy = real[0] - line, real[1] - min(self.cal.belt_width_mm, max(0.0, pick["y_mm"]))   # against the prediction, not the wall shift
            found.append({"dx": dx, "dy": dy, "speed": speed, "angle": pick.get("angle_deg"), "w": q["w"]})
            print(f"  object was {dx:+.1f} mm along, {dy:+.1f} mm across the belt from the prediction")
            n = len(found)
            print(f"  {n} object(s): mean {sum(f['dx'] for f in found) / n:+.1f} mm along, "
                  f"{sum(f['dy'] for f in found) / n:+.1f} mm across")
            self.goto_xyz(q["x"], q["y"], z + self.hover_mm - CAL_ABOVE_MM)
            print("Enter = next object, s = save W from these objects, q = quit without saving")
            key = wait_key("\n\rsq")
            if key == "q":
                return
            if key == "s":
                save_w(found)
                return
            self.c.conv.set(self.belt_pct)


def wait_key(allowed):
    while True:
        key = bp.read_key()
        if key in allowed:
            return key


def save_w(found):
    """Fit W from the jogged objects and save it in robot_cal.json."""
    pairs = [(f["angle"], f["w"]) for f in found if f["angle"] is not None]
    if not pairs:
        print("! no object had an angle: W not changed")
        return
    cal = rc.RobotCal.load()
    sign, offset, rms = rc.fit_w([a for a, _ in pairs], [w for _, w in pairs], cal.w_sign)
    print(f"W = {sign:+.0f} * angle {offset:+.1f} deg, {rms:.1f} deg rms over {len(pairs)} object(s)"
          f" (was {cal.w_sign:+.0f} * angle {cal.w_offset:+.1f})")
    cal.w_sign, cal.w_offset = sign, offset
    cal.save()
    print(f"Saved in {rc.CAL_FILE.name}")


def main():
    signal.signal(signal.SIGINT, signal.default_int_handler)   # Ctrl-C / STOP button also when started with SIGINT ignored (&)
    calibrating = "--calibrate" in sys.argv[1:]
    status = bp.fetch()
    if status is None:
        print(f"! tracker not answering at {bp.PICK_URL} - start live.py first")
    cal = bp.load_cal(status)
    c, shutdown = bp.connect()
    f = Follower(c, cal)
    try:
        f.setup()
        if calibrating:
            print("Moving check: use a slow belt speed.")
        f.belt_pct = ctl.choose_conveyor_speed()
        c.conv.set(f.belt_pct)
        f.calibrate() if calibrating else f.run()
    except KeyboardInterrupt:
        pass
    except RuntimeError as e:
        print(f"! stopped: {e}")
    finally:
        shutdown()


if __name__ == "__main__":
    main()
