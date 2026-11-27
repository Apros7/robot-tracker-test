"""
Pick cutlery off the running conveyor with the Delta X S, using the camera tracker.

Start the tracker first (other terminal):
  cd ~/robot-tracker-test && .venv/bin/python live.py --source 0
Then:
  python3 belt_pick.py

Steps:
  1. choose the attachment, confirm the gripper is open
  2. robot homes (attachment test), then measures how long the gripper takes to close
  3. robot goes to the belt middle X0 Y-90, W0 (belt standing still)
  4. gripper closes 90 %, jog Z down (+ / - 10 mm, ] / [ 1 mm per key press) until the
     fingertips are about 1 mm above the belt, Enter = pick height
  5. robot lifts EDGE_ABOVE_MM, jog Y the same way to the camera's y = 0 belt edge, Enter
  6. type the conveyor speed % - sent once, never changed again
  7. when free, prioritize.choose plans a pick of every object on /pick from where the robot
     is (move there, come down, close while following, lift, all inside the reach, see
     planner.py) and takes the first of the order that picks the most; the robot hovers
     HOVER_MM above the pick height where that plan comes down, turned to the object's angle
     (further along, if it can't make it there in time)
  8. when the object's midpoint is under it, it comes down moving with the belt, closes
     while still following the midpoint, and lifts once closed
  9. drops it at DROP_X DROP_Y next to the belt, then straight to the next object; only when
     nothing can be picked does it go to the wait pose (PICK_INSIDE_MM inside the upstream
     edge of its reach at the belt middle)
Reach and timings come from robot_motion.json (measure_motion.py) when it exists.

The tracker's pick line is robot X = 0 (calibrate with belt_follow.py --calibrate).
Robot Y comes from the tracker's y_mm (across the belt, from the y = 0 edge) and the
jogged edge. Times come from t_pick and the belt speed.
Ctrl-C stops: gripper open, conveyor stop, robot home.
"""
import json
import math
import sys
import termios
import threading
import time
import tty
import urllib.request

import controller as ctl
import planner
import prioritize

# ---------------- settings ----------------
PICK_URL = "http://127.0.0.1:8770/pick"
PICK_X = 0.0              # the pick line in robot X
MIDDLE_Y = 0.0            # belt middle in robot Y: the robot centre is over the belt centre line (11 cm to each edge)
START_Z = -729.99         # height at the belt middle before jogging down
JOG_MM = 10.0             # one + / - key press
FINE_MM = 1.0             # one ] / [ key press
EDGE_ABOVE_MM = 5.0       # lift this far above the pick height before jogging Y to the belt edge
BELT_WIDTH_MM = 221.0     # camera y_mm is clamped to 0..this (measured with a ruler)
HOVER_MM = 40.0           # wait this far above the pick height
PRECLOSE = 0.3            # gripper pre-close while waiting (0..1, stepper rounds to 10 %), None = stay open
JOG_CLOSE = 0.9           # gripper this closed while jogging the pick height and belt edge
DESCEND_S = 0.25          # come down HOVER_MM in this long, moving with the belt
CLOSE_EXTRA_S = 0.3       # keep following this much longer than the measured close time
X_DIR = -1.0              # robot X per mm of belt travel (belt carries cutlery toward -X)
REACH_MARGIN_MM = 10.0    # stay this far inside XY_MAX
PICK_INSIDE_MM = 50.0     # pick this far inside the upstream edge of the reach
CATCH_S = 0.4             # when late: pick where the object will be this much later
DROP_X = 0.0              # drop-off next to the belt
DROP_Y = 150.0
DROP_ABOVE_MM = 40.0      # release this far above the pick height
POLL_S = 0.03

# Rotation. W is always kept in -90..+90 (cable).
ROTATE = True
W_SIGN = 1.0              # robot W per tracker degree (+1 or -1)
W_OFFSET = 0.0           # W for an object lying along the belt (angle 0)
# ------------------------------------------


def wrap_w(deg):
    """Same grip orientation (the gripper is symmetric over 180), kept within -90..+90."""
    while deg > 90.0:
        deg -= 180.0
    while deg < -90.0:
        deg += 180.0
    return deg


def read_key():
    fd = sys.stdin.fileno()
    old = termios.tcgetattr(fd)
    try:
        tty.setcbreak(fd)
        return sys.stdin.read(1)
    finally:
        termios.tcsetattr(fd, termios.TCSADRAIN, old)


def jog(label, value, lo, hi, send, step_sign):
    """+ / - moves `value` by JOG_MM, ] / [ by FINE_MM (in step_sign direction for + and ]); Enter returns it."""
    print(f"{label}: + / - moves {JOG_MM:.0f} mm, ] / [ {FINE_MM:.0f} mm, Enter = done")
    steps = {"+": JOG_MM, "-": -JOG_MM, "]": FINE_MM, "[": -FINE_MM}
    while True:
        key = read_key()
        if key in ("\n", "\r"):
            print(f"  -> {value:.2f}")
            return value
        if key not in steps:
            continue
        step = steps[key] * step_sign
        new = min(hi, max(lo, value + step))
        if new == value:
            print(f"  limit {value:.2f}")
            continue
        value = new
        send(value)
        print(f"  {value:.2f}")


class Picker:
    def __init__(self, c):
        self.c = c
        self.w = 0.0
        self.pick_z = None
        self.edge_y = None
        self.y_sign = 1.0
        self.close_s = 0.0
        self.motion = self.seq = None   # planning models, built after setup()
        self.waiting = False            # at the wait pose

    def goto(self, y, z, w=None, x=PICK_X, feed=ctl.FEED):
        w = self.w if w is None else w
        ok, self.reply = self.c.robot_cmd(f"G01 X{x:.2f} Y{y:.2f} Z{z:.2f} W{w:.1f} F{feed:.1f}")
        self.c.pos, self.c.at_home, self.w = (x, y, z), False, w
        return ok

    def reach_x(self, y):
        """Robot X of the upstream (in) and downstream (out) edge of the reach at this Y."""
        r = max(0.0, (ctl.XY_MAX - REACH_MARGIN_MM) ** 2 - y ** 2) ** 0.5
        return -X_DIR * r, X_DIR * r

    def robot_y(self, y_mm):
        y_mm = min(BELT_WIDTH_MM, max(0.0, y_mm))
        return self.edge_y + self.y_sign * y_mm

    @property
    def hover_z(self):
        return min(START_Z, self.pick_z + HOVER_MM)

    def measure_close(self):
        att = self.c.att
        if not isinstance(att, ctl.FingerGripper):
            return
        if PRECLOSE:
            att.close_to(PRECLOSE)
        t0 = time.time()
        att.grab()   # empty, so the servo gripper closes all the way
        self.close_s = time.time() - t0
        att.release()
        print(f"  gripper close {'from pre-close ' if PRECLOSE else ''}takes {self.close_s:.2f} s")

    def setup(self):
        print("Homing")
        self.c.start()
        self.measure_close()
        print(f"To the belt middle X{PICK_X:.0f} Y{MIDDLE_Y:.0f} Z{START_Z} W0")
        self.c.lift()
        self.goto(MIDDLE_Y, START_Z, 0.0)
        gripper = isinstance(self.c.att, ctl.FingerGripper)
        if gripper:
            print(f"  gripper {JOG_CLOSE:.0%} closed, so the fingertips show the height")
            self.c.att.close_to(JOG_CLOSE)
        y = MIDDLE_Y
        self.pick_z = jog("Pick height (+ = down)", START_Z, ctl.Z_MIN, START_Z,
                          lambda z: self.goto(y, z), -1)
        edge_z = min(START_Z, self.pick_z + EDGE_ABOVE_MM)
        print(f"  up {edge_z - self.pick_z:.0f} mm, so the fingers don't drag on the belt")
        self.goto(y, edge_z)
        reach = (ctl.XY_MAX ** 2 - PICK_X ** 2) ** 0.5
        self.edge_y = jog("Y to the camera's y = 0 belt edge (+ = +Y)", MIDDLE_Y, -reach, reach,
                          lambda v: self.goto(v, edge_z), 1)
        if abs(self.edge_y - MIDDLE_Y) < 1:
            raise SystemExit("The edge can't be the middle. Start again.")
        self.y_sign = 1.0 if MIDDLE_Y > self.edge_y else -1.0
        print(f"  belt edge Y{self.edge_y:.1f}, belt runs {'+' if self.y_sign > 0 else '-'}Y from it "
              f"(middle by width: Y{self.robot_y(BELT_WIDTH_MM / 2):.1f})")
        far = self.robot_y(BELT_WIDTH_MM)
        if abs(far) > reach:
            print(f"  ! far edge Y{far:.1f} is outside the reach, picks there will be clamped")
        self.goto(self.edge_y, self.hover_z)
        self.goto(MIDDLE_Y, self.hover_z)
        if gripper and PRECLOSE:
            self.c.att.close_to(PRECLOSE)
        elif gripper:
            self.c.att.release()

    def wait_pose(self):
        x_in, _ = self.reach_x(MIDDLE_Y)
        self.goto(MIDDLE_Y, self.hover_z, 0.0 if ROTATE else self.w, x_in + X_DIR * PICK_INSIDE_MM)
        if isinstance(self.c.att, ctl.FingerGripper) and PRECLOSE:
            self.c.att.close_to(PRECLOSE)

    def target_w(self, pick):
        if not ROTATE or pick.get("angle_deg") is None:
            return self.w
        return wrap_w(W_SIGN * pick["angle_deg"] + W_OFFSET)

    def build_models(self):
        """Planner models from the setup just done and robot_motion.json (measured reach and timing)."""
        cal = planner.load_calibration()
        self.motion = planner.motion_from(cal, radius=ctl.XY_MAX - REACH_MARGIN_MM)
        self.seq = planner.sequence_from(
            cal, hover_mm=self.hover_z - self.pick_z, descend_s=DESCEND_S, close_s=self.close_s,
            close_extra_s=CLOSE_EXTRA_S, lift_mm=self.hover_z - self.pick_z, drop_xy=(DROP_X, DROP_Y),
            drop_above_mm=DROP_ABOVE_MM)
        print(f"  planning with {'robot_motion.json' if cal else 'guessed timings (no robot_motion.json)'}: "
              f"accel {self.motion.accel:.0f} mm/s^2, reach {'measured' if self.motion.reach_polar else 'circle'}")

    def choose(self, data, done):
        """Next object by prioritize.choose, planned from where the robot is now."""
        if not data:
            return None
        targets, speed = prioritize.targets_from_pick(data, time.time(), done)
        if not targets:
            return None
        frame = planner.Frame.from_belt_pick(data["pick_line_mm"], self.edge_y, self.y_sign, PICK_X, X_DIR)
        return prioritize.choose(targets, speed, frame, self.motion, self.seq, self.c.pos[:2])

    def run(self):
        """Pick the best next object; go to the wait pose only when nothing can be picked."""
        done = set()
        if self.motion is None:
            self.build_models()
        print("Waiting for cutlery. Ctrl-C stops.")
        self.wait_pose()
        self.waiting = True
        while True:
            data = fetch()
            choice = self.choose(data, done)
            if choice is None:
                if not self.waiting:
                    self.wait_pose()
                    self.waiting = True
                time.sleep(POLL_S)
                continue
            self.waiting = False
            pick = choice.target.pick
            done.add(pick["id"])
            print(f"  chose id {pick['id']} (order {choice.order}, {choice.picks} pickable), "
                  f"down in {choice.plan.t_down:.2f} s, slack {choice.plan.slack_s:.2f} s")
            if self.pick(pick, data["speed_mm_s"], start_x=float(choice.plan.xy_down[0])):
                self.drop()

    def pick(self, pick, speed, start_x=None):
        """Come down onto the object's midpoint moving with the belt, close while following, lift."""
        reach = ctl.XY_MAX - REACH_MARGIN_MM
        y = max(-reach, min(reach, self.robot_y(pick["y_mm"])))
        w = self.target_w(pick)
        x_in, x_out = self.reach_x(y)
        t_pick = pick["t_pick"]

        def x_at(t):
            return PICK_X + X_DIR * speed * (t - t_pick)

        def t_at(x):
            return t_pick + (x - PICK_X) / (X_DIR * speed)

        follow_s = DESCEND_S + self.close_s + CLOSE_EXTRA_S   # time moving with the object
        angle = "-" if pick.get("angle_deg") is None else f"{pick['angle_deg']:.0f}"
        print(f"id {pick['id']}: y {pick['y_mm']:.0f} mm -> Y{y:.1f}, angle {angle} -> W{w:.0f}, "
              f"belt {speed:.0f} mm/s, pick line in {t_pick - time.time():.2f} s")

        # Wait above where the midpoint will be, moving there in time (further along if late).
        x = x_in + X_DIR * PICK_INSIDE_MM if start_x is None else start_x  # start_x: the planner's
        while True:
            ahead = x_at(time.time() + CATCH_S)
            if X_DIR * (ahead - x) > 0:
                x = ahead
            x_end = x + X_DIR * speed * follow_s
            outside = self.motion is not None and not (self.motion.inside(x, y) and self.motion.inside(x_end, y))
            if X_DIR * (x_end - x_out) > 0 or outside:
                print("  past the reach, skipped")
                return False
            self.goto(y, self.hover_z, w, x)
            t_pick, speed = refresh(pick, t_pick, speed)
            if time.time() <= t_at(x):
                break
            print(f"  late by {time.time() - t_at(x):.2f} s at X{x:.0f}, picking further along")
        while time.time() < t_at(x):
            time.sleep(0.002)
            if t_at(x) - time.time() > 0.2:
                t_pick, speed = refresh(pick, t_pick, speed)

        # Down onto the midpoint while moving with it, then follow it while the gripper closes.
        start_late = time.time() - t_at(x)
        x_down = x + X_DIR * speed * DESCEND_S
        if not self.goto(y, self.pick_z, w, x_down, math.hypot(speed * DESCEND_S, self.hover_z - self.pick_z) / DESCEND_S) or self.reply:
            print(f"  ! robot on the way down to X{x_down:.0f} Z{self.pick_z:.1f}: {self.reply or 'no Ok'}")
        held = []
        closing = threading.Thread(target=lambda: held.append(self.c.att.grab()))
        closing.start()
        x_closed = x_down + X_DIR * speed * (self.close_s + CLOSE_EXTRA_S)
        self.goto(y, self.pick_z, w, x_closed, speed)
        closing.join()
        print(f"  started {start_late:+.2f} s from the midpoint's arrival, closed following X{x_down:.0f} -> X{x_closed:.0f}")
        self.goto(y, self.hover_z, w, x_closed)
        if held and held[0] is False:
            print("  ! nothing gripped, not dropping")
            self.c.att.release()
            return False
        return True

    def drop(self):
        t0 = time.time()
        if not self.goto(DROP_Y, self.pick_z + DROP_ABOVE_MM, self.w, DROP_X):
            print("  ! robot did not accept the drop-off move")
        for line in self.reply:
            print(f"  robot: {line}")
        print(f"  to drop-off X{DROP_X:.0f} Y{DROP_Y:.0f} Z{self.pick_z + DROP_ABOVE_MM:.0f} took {time.time() - t0:.2f} s")
        self.c.att.release()


def fetch():
    try:
        with urllib.request.urlopen(PICK_URL, timeout=0.3) as r:
            return json.load(r)
    except (OSError, ValueError):
        return None


def next_pick(done):
    """The next object not in `done` that hasn't reached the pick line, and the belt speed."""
    data = fetch()
    if not data or not data.get("speed_mm_s"):
        return None, None
    for pick in data["picks"]:
        if pick["id"] not in done and pick["t_pick"] > time.time():
            return pick, data["speed_mm_s"]
    return None, None


def refresh(pick, t_pick, speed):
    """The tracker's newest t_pick and belt speed for this object (old values once it's gone)."""
    data = fetch()
    for p in (data or {}).get("picks", []):
        if p["id"] == pick["id"] and data.get("speed_mm_s"):
            return p["t_pick"], data["speed_mm_s"]
    return t_pick, speed


def main():
    if fetch() is None:
        print(f"! tracker not answering at {PICK_URL} - start live.py first")
    att = ctl.choose_attachment()
    if isinstance(att, ctl.StepperGripper):
        input("Make sure the gripper is fully OPEN, then press Enter ...")
    conv = ctl.Conveyor()
    robot = ctl.find_devices(att, conv)
    c = ctl.Controller(robot, att, conv)
    p = Picker(c)
    try:
        p.setup()
        speed = ctl.choose_conveyor_speed()
        conv.set(speed)
        p.run()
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
