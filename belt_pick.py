"""
Pick cutlery off the running conveyor with the Delta X S, using the camera tracker.

Start the tracker first (other terminal):
  cd ~/robot-tracker-test && .venv/bin/python live.py --source 0
Then:
  python3 belt_pick.py

Needs robot_cal.json from `python3 robot_calibration.py` (where the belt is in robot
coordinates, see robot_calibration.py). Steps:
  1. choose the attachment, confirm the gripper is open
  2. robot does G28 (every connect: W's angle is only known after it) and, with a gripper, turns
     W to W_ZERO (perpendicular to the belt); then the attachment test, home, and it measures
     how long the gripper takes to close
  3. asks whether the gripper fingers were swapped. If so, the robot goes over the middle touch
     at FINGER_START_Z (or FINGER_ABOVE_MM above the old height if that is higher) and you jog z (+ / - 10 mm, ] / [ 1 mm) until the tips just touch the
     belt; every height in robot_cal.json moves by the difference and is saved. If not, the
     saved heights are used
  4. start check: fingertips WALL_OVER_MM above the top of the wall at the outer edge, right over
     its inner face, then the same at the inner edge, then CHECK_ABOVE_MM above the belt middle,
     CHECK_PAUSE_S each, so you see it still fits. Nothing is asked or corrected; if it is off,
     rerun robot_calibration.py
  5. type the conveyor speed % - sent once, never changed again
  6. for each object, from wherever the robot is (waiting point or drop spot), it works out the
     earliest belt x inside its reach (from PICK_INSIDE_MM inside the upstream edge) that it can
     be HOVER_MM above before the object's grip point gets there (that move at F900 even when W
     turns) (/pick gives the grip point grip.py
     chose, or the midpoint without outlines; plan_hover: estimated move time
     move_time, MOVE_MM_S / MOVE_FIXED_S, plus SETTLE_S), at the object's y, turned to its angle.
     If it is still late on arrival it jumps further along
  7. when the grip point is under it, it comes down moving with the belt, closes
     while still following it (close time + CLOSE_EXTRA_S), and lifts once closed. It always
     goes on to the drop: the gripper's "nothing gripped" was wrong every time
  8. lifts in one straight move up to the robot's top (CROSS_Z, home height) and toward the drop
     spot, getting up there where the gripper reaches the wall (Walls.lift_point), then one
     straight move to the drop spot's X Y as high as it is reachable (Walls.drop_point), both at
     DROP_FEED (900). The gripper starts opening DROP_EARLY_S before the estimated arrival
     (Walls.open_delay, never before DROP_PAST_WALL_MM past the wall), so the moving gripper throws
     the piece out; the robot turns back as soon as it is at the drop spot. A servo gripper opens
     at DROP_OPEN (90 %) of the ST3215's top speed, with DROP_ACC (max) acceleration
  9. after the drop it goes on to the next object it can still catch (the earliest one in /pick
     that plan_hover finds a spot for, also ones past the tracker's pick line), across above the
     walls and down between them. Only when there is none does it go back to the waiting point

No side walls (operator 2026-11-26: the walls are gone from the rig, so there is no question about
them any more): Picker always uses Walls(cal, present=False). Every move is straight, the start check
goes CHECK_ABOVE_MM above the edge touches and the middle, and step 8 is one straight move from the
grip across to the drop spot's Y at the grip's robot X, THROW_ABOVE_MM over the belt, opening on the
way (not before DROP_PAST_WALL_MM past the belt edge). The Walls class still holds the code for walls
(present=True: Picker.route goes up WALL_OVER_MM over them, pick_y shifts grips off them); nothing
runs it now, only the tests.

Feeds that move with the belt are belt speed * RobotCal.scale (robot units are not true mm).
Positions are belt mm until the last moment: the object is at belt x = pick_line_mm +
speed * (t - t_pick), at the tracker's y_mm, and RobotCal turns that into robot X, Y and the
belt surface Z there. The tracker's pick line can be anywhere; it only fixes when t_pick is.
Every move is checked against controller.WORKSPACE before it is sent, and a move the robot
refuses stops the run (RuntimeError), because the robot is then not where the script thinks.
Ctrl-C (or STOP on the touchscreen, robot_stop.py) stops: gripper open, conveyor stop, robot home.
"""
import json
import math
import signal
import sys
import termios
import threading
import time
import tty
import urllib.request

import numpy as np

import controller as ctl
import gripper_spec
import robot_calibration as rc

# ---------------- settings ----------------
PICK_URL = "http://127.0.0.1:8770/pick"
JOG_MM = 10.0             # one + / - key press (degrees for W)
FINE_MM = 1.0             # one ] / [ key press
CHECK_ABOVE_MM = 5.0      # start check: fingertips this far above the middle touch
CHECK_PAUSE_S = 1.0       # start check: stay this long over each wall and the middle
FINGER_START_Z = -800.0   # after a finger swap: start jogging the height at this robot Z (operator 2026-11-22; was 30 mm above the old belt)
FINGER_ABOVE_MM = 30.0    # ... or this far above the old belt surface, if that is higher
FINGER_BELOW_MM = 40.0    # ... and jog at most this far below it (2026-11-17: the jog went to Z_MIN, 94 mm below)
GRIP_ABOVE_MM = 1.0       # fingertips this far above the belt surface (the touches) when closing
BELT_WIDTH_MM = rc.BELT_WIDTH_MM   # camera y_mm is clamped to 0..this
HOVER_MM = 50.0           # wait this far above the belt surface (operator 2026-11-26: 50, the belt is now at Z -792, so
                          #   80 would be above the robot's top -730; 2026-11-12: 40 was too low, stones)
PRECLOSE = 0.3            # gripper pre-close while waiting (0..1, stepper rounds to 10 %), None = stay open
JOG_CLOSE = 0.9           # gripper this closed while jogging, so the fingertips show the height
DESCEND_FEED = 900.0      # come down HOVER_MM at about this F, moving with the belt (operator 2026-11-16; was 160 mm/s)
DESCEND_S = 0.17          # ... which takes this long: ESTIMATE for 50 mm, from 80 mm down at F900 Oked after 0.208 s
                          #   (2026-11-17; the robot Oks a G01 when it's done), taken as acceleration-limited
                          #   (t ~ sqrt(distance): 0.164 s); measure it. Was HOVER_MM / DESCEND_FEED = 0.09, so x_down was aimed for
                          #   0.09 s and the fingers landed ~0.12 s x belt speed (~10 mm) behind the midpoint
CLOSE_EXTRA_S = 0.15      # keep following this much longer than the close time (operator 2026-11-17: follow the
                          #   object 0.15 s after the pneumatic CLOSE_S 0.1, to be sure it's closed; was 0;
                          #   0.3 for the servo gripper)
REACH_MARGIN_MM = 10.0    # picks stay this far inside controller.WORKSPACE
PICK_INSIDE_MM = 50.0     # pick this far inside the upstream edge of the reach
CATCH_S = 0.4             # when late: pick where the object will be this much later
MOVE_MM_S = 750.0         # estimated mean robot speed of a move to the hover point (robot units/s),
MOVE_FIXED_S = 0.10       #   plus this per move. Fit to 24 moves on 2026-11-12: 0.07 s + d / 834 (1 of 24 late, by 0.08 s,
                          #   with these). Each pick prints the estimate against the real move time; retune from that
SETTLE_S = 0.05           # be above the spot at least this long before the object's midpoint
PLAN_STEP_MM = 5.0        # plan_hover tries hover spots this far apart along the belt
DROP_FEED = 900.0         # lift after the grip, to the drop spot and back to waiting at this F
SERVO_MAX_SPEED = 3073    # ST3215 top speed, counts/s: 45 rpm (0.222 s / 60 deg) @ 12 V datasheet, unverified
DROP_OPEN = 0.9           # servo gripper opens at the drop at this fraction of SERVO_MAX_SPEED
DROP_ACC = 254            # ST3215 acceleration register (x100 counts/s^2, 254 = max) while opening at the drop
SERVO_ACC = 50            # what ~/gripper's Gripper() sets; put back after the drop
POLL_S = 0.03
PICK_MIN_CONF = None      # skip objects whose mean detection confidence (/pick "conf") is below this; None = off.
                          #   For stones taken for metal: set it once the logged conf of stones vs metal is known
ROTATE = True             # turn W to the object's angle (RobotCal.w_for)
W_TURN_FEED = 0.8         # moves that turn W more than W_TURN_MIN_DEG run at this fraction of their F
W_TURN_MIN_DEG = 1.0
# Side walls along both belt edges (Walls). Below their top + WALL_OVER_MM the gripper's outline stays
# inside them; everything else (drop spot, crossing the belt) happens above that height.
WALL_MM = 75.0            # wall height above the belt surface (the touches)
WALL_INSET_MM = 0.0       # the walls' inner faces are this far inside the belt edges y 0 / y BELT_WIDTH_MM
WALL_OVER_MM = 21.0       # fingertips cross over the walls this far above their top (15 until 2026-11-16: held
                          #   metal hit the wall). 21 is the most that keeps the drop spot Y 200 in WORKSPACE
WALL_SIDE_MM = 7.0        # below that, the gripper's outline stays this far from the walls' faces
TOOL_ACROSS_MM = gripper_spec.TOOL_ACROSS_MM   # gripper centre to the outside of a fingertip, fully open (43)
TOOL_ALONG_MM = gripper_spec.TOOL_ALONG_MM     # half the tool width the other way round (9)
EDGE_SHIFT_MAX_MM = 18.0  # an object nearer a wall is gripped this much off its midpoint at most (fully open), else skipped:
                          #   operator chose 18 (2026-11-10): try and see; 61 mm between the open claw tips (measured) / 2 = 30.5
DROP_EARLY_S = 0.1        # open this long before the estimated arrival at the drop spot, so the moving gripper
                          #   throws the piece out (operator 2026-11-16); = the pneumatic gripper's OPEN_S 0.1
CROSS_Z = ctl.HOME_POS[2]  # the lift after a grip crosses the wall at the robot's top (home, -730; operator 2026-11-16)
DROP_PAST_WALL_MM = 30.0  # but never before the gripper centre is (estimated) this far past the wall face
                          #   (past the belt edge without walls)
THROW_ABOVE_MM = HOVER_MM  # without walls: throw from this far above the belt surface, at the grip's robot X
                          #   (operator 2026-11-20: no walls, throw out at any X; same height as the hover, so
                          #   the move to the next object is level). Unverified on the rig
# ------------------------------------------

wrap_w = rc.wrap_w


def read_key():
    fd = sys.stdin.fileno()
    old = termios.tcgetattr(fd)
    try:
        tty.setcbreak(fd)
        return sys.stdin.read(1)
    finally:
        termios.tcsetattr(fd, termios.TCSADRAIN, old)


def reach_radius(cal):
    """Robot XY radius picks stay inside: controller.WORKSPACE at the belt surface and at the
    hover height (the narrower), less REACH_MARGIN_MM."""
    z = cal.z_at(*cal.to_robot(cal.line_mm, BELT_WIDTH_MM / 2))
    return min(ctl.max_radius(z), ctl.max_radius(z + HOVER_MM)) - REACH_MARGIN_MM


class Walls:
    """The side walls along both belt edges, in robot coordinates. They run along robot X (like the
    belt), with their inner faces at robot Y `lo` and `hi` and their top WALL_MM above the highest belt
    touch. Below `over_z` (WALL_OVER_MM above the top) the gripper's outline, TOOL_ACROSS_MM x
    TOOL_ALONG_MM turned with W, must stay WALL_SIDE_MM inside both faces; at or above it, it may go
    anywhere. Rebuild after the calibration's heights move (finger swap).
    present False (the start question said no walls): everything is clear, `room` is unlimited, `lo` /
    `hi` are the belt edges (for open_delay) and the drop is a throw at the grip's X (drop_point)."""

    def __init__(self, cal, present=True):
        self.cal = cal
        self.present = present
        inset = WALL_INSET_MM if present else 0.0
        faces = [float(cal.to_robot(cal.line_mm, y)[1]) for y in (inset, BELT_WIDTH_MM - inset)]
        self.lo, self.hi = min(faces), max(faces)
        self.top = max(z for _, z in cal.z_profile) + WALL_MM
        self.over_z = self.top + WALL_OVER_MM

    def half_width(self, w):
        """Robot Y from the gripper centre to the outside of its outline at program W w. W grips an
        object lying at tracker angle sign * (W - offset); the open fingers sit across that line."""
        a = math.radians(self.cal.w_sign * (w - self.cal.w_offset))
        return TOOL_ACROSS_MM * abs(math.cos(a)) + TOOL_ALONG_MM * abs(math.sin(a))

    def widest(self, w0, w1):
        """The largest half_width while W turns from w0 to w1 (when W turns isn't known exactly)."""
        return max(self.half_width(w0 + (w1 - w0) * i / 30) for i in range(31))

    def room(self, w0, w1=None):
        """Robot Y range (lo, hi) the gripper centre may be in below over_z while W is anywhere from
        w0 to w1 (default w0). lo > hi: nowhere. Unlimited without walls."""
        if not self.present:
            return -math.inf, math.inf
        m = self.widest(w0, w0 if w1 is None else w1) + WALL_SIDE_MM
        return self.lo + m, self.hi - m

    def clear(self, p, w0, w1=None):
        """True when the gripper at robot (X, Y, Z) p is off the walls with W anywhere from w0 to w1."""
        if not self.present or p[2] >= self.over_z - 1e-6:
            return True
        lo, hi = self.room(w0, w1)
        return lo - 1e-6 <= p[1] <= hi + 1e-6

    def path_clear(self, start, end, w0, w1):
        """True when every point of the straight move start -> end is clear, with W anywhere from w0 to
        w1 at every point (G01 is assumed to turn W along the way, but that is unverified)."""
        n = max(4, int(math.dist(start, end) / 5.0))
        return all(self.clear([a + (b - a) * i / n for a, b in zip(start, end)], w0, w1) for i in range(n + 1))

    def above(self, p):
        """Robot (X, Y, over_z) above p, X moved toward 0 when straight up is out of controller.WORKSPACE
        (Y kept, so the move up runs along the walls). RuntimeError when Y is out of reach up there."""
        r = ctl.max_radius(self.over_z) - REACH_MARGIN_MM
        if abs(p[1]) > r:
            raise RuntimeError(f"Y{p[1]:.0f} is out of reach at Z{self.over_z:.0f} (over the walls)")
        half = math.sqrt(r * r - p[1] * p[1])
        return max(-half, min(half, float(p[0]))), float(p[1]), self.over_z

    def face_near(self, y):
        """Robot Y of the wall face nearer robot Y y."""
        return self.lo if abs(y - self.lo) < abs(y - self.hi) else self.hi

    def lift_point(self, p, drop, w):
        """Robot (X, Y, Z) a gripper at p (between the walls, at W w) lifts to in one straight G01 on
        its way to the drop spot (X, Y): the robot's top (CROSS_Z, home height) where the outline
        reaches the wall the drop is beyond (Walls.room at w, 0.5 mm inside), so the lift moves toward
        the drop while it rises and is high over the wall before it could touch it. X moves toward the
        drop in proportion, and toward 0 when the reach up there (WORKSPACE less REACH_MARGIN_MM) needs
        it. Straight up to over_z (Walls.above) when the drop isn't beyond a wall or Y is out of reach."""
        lo, hi = self.room(w)
        if drop[1] > self.hi and hi - 0.5 > p[1]:
            y = hi - 0.5
        elif drop[1] < self.lo and lo + 0.5 < p[1]:
            y = lo + 0.5
        else:
            return self.above(p)
        r = ctl.max_radius(CROSS_Z) - REACH_MARGIN_MM
        if abs(y) > r:
            return self.above(p)
        x = p[0] + (drop[0] - p[0]) * (y - p[1]) / (drop[1] - p[1])
        half = math.sqrt(r * r - y * y)
        return max(-half, min(half, float(x))), float(y), CROSS_Z

    def drop_point(self, drop):
        """Robot (X, Y, Z) the gripper throws from: the drop spot's X Y at the highest Z, from CROSS_Z
        down to over_z in 0.5 steps, where controller.WORKSPACE reaches it (its Z doesn't matter, the
        piece falls from there; the saved drop Z is not used). RuntimeError when not even over_z does.
        Without walls: X Y at THROW_ABOVE_MM over the highest belt touch, X pulled toward 0 (1 mm
        steps) until it is reachable; the caller passes the grip's X, so the throw goes straight across."""
        if not self.present:
            z = self.top - WALL_MM + THROW_ABOVE_MM
            x = float(drop[0])
            while not ctl.reachable(x, drop[1], z):
                if x == 0.0:
                    raise RuntimeError(f"drop Y{drop[1]:.0f} is out of reach at Z{z:.0f}")
                x = math.copysign(max(0.0, abs(x) - 1.0), x)
            return x, float(drop[1]), z
        z = CROSS_Z
        while z >= self.over_z - 1e-6:
            if ctl.reachable(drop[0], drop[1], z):
                return float(drop[0]), float(drop[1]), z
            z -= 0.5
        raise RuntimeError(f"drop spot X{drop[0]:.0f} Y{drop[1]:.0f} is out of reach over the walls (Z{self.over_z:.0f})")

    def open_delay(self, start, drop, move_s):
        """Seconds after sending the straight move start -> drop (robot X, Y, Z above the walls,
        estimated to take move_s) to start opening the gripper: DROP_EARLY_S before the estimated
        arrival, but not before the gripper centre is (on a linear estimate) DROP_PAST_WALL_MM past
        the face of the wall the drop is beyond (the belt edge without walls). move_s when the drop is
        between them."""
        if drop[1] > self.hi:
            y_open = self.hi + DROP_PAST_WALL_MM
        elif drop[1] < self.lo:
            y_open = self.lo - DROP_PAST_WALL_MM
        else:
            return move_s
        f = (y_open - start[1]) / (drop[1] - start[1]) if drop[1] != start[1] else 1.0
        return min(move_s, max(move_s - DROP_EARLY_S, move_s * min(1.0, max(0.0, f))))


def send(c, x, y, z, w, feed=ctl.FEED):
    """Straight G01 to robot X, Y, Z (robot units), program W (degrees, 0 = cable-neutral, sent as
    controller.robot_w). Raises RuntimeError, without sending, when the point is outside
    controller.WORKSPACE or W beyond W_RANGE, and when the robot refuses it."""
    try:
        robot_w = ctl.robot_w(w)
    except ValueError as e:
        raise RuntimeError(str(e)) from None
    if not ctl.reachable(x, y, z):
        raise RuntimeError(f"X{x:.0f} Y{y:.0f} Z{z:.0f} is outside the working space"
                           f" (radius {ctl.max_radius(z):.0f} at that height), not sent")
    ok, reply = c.robot_cmd(f"G01 X{x:.2f} Y{y:.2f} Z{z:.2f} W{robot_w:.1f} F{feed:.1f}")
    if not ok:
        c.pos = None
        raise RuntimeError(f"robot did not do X{x:.0f} Y{y:.0f} Z{z:.0f}: {reply or 'no Ok'}")
    c.pos, c.at_home = (x, y, z), False
    return reply


def send_pos(c, pos, feed=ctl.FEED):
    """Straight G01 to pos {"x", "y", "z", "w"} (robot mm and degrees), see send()."""
    send(c, pos["x"], pos["y"], pos["z"], pos["w"], feed)
    return True


def travel(c, pos):
    """To pos via the travel height (controller.travel_height): up, across, down."""
    start = c.pos or (pos["x"], pos["y"], ctl.SAFE_Z)
    z = ctl.travel_height(start, (pos["x"], pos["y"], pos["z"]))
    if c.pos and z > c.pos[2] and ctl.reachable(c.pos[0], c.pos[1], z):
        send_pos(c, {"x": c.pos[0], "y": c.pos[1], "z": z, "w": pos["w"]})
    send_pos(c, dict(pos, z=z))
    send_pos(c, pos)


def jog_axes(c, pos, axes="xyzw", walls=None, z_min=ctl.Z_MIN):
    """Jog pos in place: x / y / z / w pick the axis, + / - move JOG_MM, ] / [ FINE_MM
    (degrees for w), Enter returns pos. Stays inside controller.WORKSPACE, Z >= z_min,
    W -W_RANGE..+W_RANGE and, given `walls` (Walls), off the walls."""
    axis = axes[0]
    print(f"  Press {', '.join(axes)} to choose the axis to move (now: {axis}).\n"
          f"  Then + / - move {JOG_MM:.0f} mm, ] / [ move {FINE_MM:.0f} mm"
          + (" (z: + = up, - = down)" if "z" in axes else "") + ". Enter = done.")
    steps = {"+": JOG_MM, "-": -JOG_MM, "]": FINE_MM, "[": -FINE_MM}
    while True:
        key = read_key()
        if key in ("\n", "\r"):
            print(f"  -> X{pos['x']:.1f} Y{pos['y']:.1f} Z{pos['z']:.1f} W{pos['w']:.0f}")
            return pos
        if key in axes:
            axis = key
            print(f"  axis {axis}" + ("  (+ = up, - = down)" if axis == "z" else ""))
            continue
        if key not in steps:
            continue
        new = dict(pos)
        new[axis] += steps[key]
        if axis == "z":
            new["z"] = min(ctl.HOME_POS[2], max(z_min, new["z"]))
        if axis == "w":
            new["w"] = min(ctl.W_RANGE, max(-ctl.W_RANGE, new["w"]))
        xyz, new_xyz = [pos[k] for k in "xyz"], [new[k] for k in "xyz"]
        if (new == pos or not ctl.reachable(*new_xyz)
                or walls and not walls.path_clear(xyz, new_xyz, pos["w"], new["w"])):
            print(f"  limit {axis.upper()}{pos[axis]:.1f}")
            continue
        pos.update(new)
        send_pos(c, pos)
        print(f"  {axis.upper()}{pos[axis]:.1f}")


def finger_start_z(old_z):
    """Robot Z where reset_height starts: FINGER_START_Z, or FINGER_ABOVE_MM above the old belt
    height `old_z` when that is higher."""
    return max(FINGER_START_Z, old_z + FINGER_ABOVE_MM)


def reset_height(c, cal):
    """After a finger swap: over the middle touch at finger_start_z, the operator jogs z (no lower
    than FINGER_BELOW_MM under it) until the tips just touch the belt, and every height in `cal` moves by the difference, saved to
    robot_cal.json. Returns the change in robot units (+ = up)."""
    if isinstance(c.att, ctl.FingerGripper):
        c.att.close_to(JOG_CLOSE)
    x, y, z = cal.middle()
    pos = {"x": x, "y": y, "z": finger_start_z(z), "w": 0.0}
    travel(c, pos)
    print(f"\nBelt middle at Z{pos['z']:.1f}, {pos['z'] - z:.0f} mm above the old height Z{z:.1f}. Jog z down until the fingertips just touch the belt.")
    print(f"  (lowest: Z{z - FINGER_BELOW_MM:.1f}, {FINGER_BELOW_MM:.0f} mm below the old height; lower than that: python3 robot_calibration.py)")
    q = jog_axes(c, pos, "z", z_min=z - FINGER_BELOW_MM)
    dz = q["z"] - z
    cal.shift_z(dz)
    cal.save()
    print(f"  heights moved {dz:+.1f} mm (belt middle now Z{q['z']:.1f}), saved in {rc.CAL_FILE.name}")
    send_pos(c, dict(q, z=q["z"] + CHECK_ABOVE_MM))
    return dz


def load_cal(status):
    """robot_cal.json, warning when the camera was recalibrated after it was made."""
    cal = rc.RobotCal.load()
    if cal is None:
        raise SystemExit(f"! no {rc.CAL_FILE.name} (or the old tape-measure one): run python3 robot_calibration.py first")
    now = (status or {}).get("camera_cal_id")
    if now and cal.camera_cal_id and now != cal.camera_cal_id:
        print(f"! the camera was recalibrated after the robot calibration ({cal.made}): belt mm may have moved,"
              " run python3 robot_calibration.py")
    return cal


class Picker:
    hover_mm = HOVER_MM

    def __init__(self, c, cal):
        self.c = c
        self.cal = cal
        self.walls = Walls(cal, present=False)   # no walls on the rig since 2026-11-26
        self.has_walls = False
        self.w = 0.0
        self.close_s = 0.0
        self.idle = None           # why choose found nothing (None: nothing on the belt)
        self.reply = []
        self.opening = None        # gripper opening thread started on the way to the drop
        self.preparing = None      # thread finishing that opening and pre-closing, during the move to the next object

    def goto_xyz(self, x, y, z, w=None, feed=ctl.FEED, slow_turns=True):
        """To robot X, Y, Z (see send) by `route`, so off the walls: one straight G01 when that is
        clear. A G01 that turns W runs at W_TURN_FEED x feed (G01 interpolates W over the same time
        as X Y Z, so that turns W 20 % slower too), unless slow_turns is False."""
        w = self.w if w is None else w
        # Check what the G-code will say: send rounds X Y Z to 0.01 and robot W to 0.1
        x, y, z = (round(float(v), 2) for v in (x, y, z))
        w = round(ctl.W_ZERO + w, 1) - ctl.W_ZERO
        for *p, pw in self.route(self.c.pos, self.w, (x, y, z), w):
            f = feed * W_TURN_FEED if slow_turns and abs(pw - self.w) > W_TURN_MIN_DEG else feed
            self.reply = send(self.c, *p, pw, f)
            self.w = pw
        return True

    def route(self, start, w0, end, w1):
        """Waypoints [(X, Y, Z, W)] from robot `start` at W w0 to `end` at W w1 that keep the gripper
        off the walls (Walls): straight when that is clear; else turn W first, then straight; else up
        to the walls' over_z, across, and down. start None (position unknown) counts as straight
        above `end`. RuntimeError when `end` itself touches a wall."""
        walls, end = self.walls, tuple(float(v) for v in end)
        if not walls.clear(end, w1):
            raise RuntimeError(f"X{end[0]:.0f} Y{end[1]:.0f} Z{end[2]:.0f} W{w1:.0f} would touch a wall, not sent")
        start = tuple(start) if start else (end[0], end[1], ctl.SAFE_Z)
        if walls.path_clear(start, end, w0, w1):
            return [(*end, w1)]
        if walls.clear(start, w0, w1) and walls.path_clear(start, end, w1, w1):
            return [(*start, w1), (*end, w1)]
        points = []
        if start[2] < walls.over_z:
            points.append((*walls.above(start), w0))
        if end[2] < walls.over_z:
            points.append((*walls.above(end), w1))
        return points + [(*end, w1)]

    def route_time(self, start, end, w, slow_turns=True):
        """Estimated seconds (move_time) along route from robot (X, Y, Z) start at the current W to end
        at W w (goto_xyz's slow_turns)."""
        t, w0 = 0.0, self.w
        for *p, pw in self.route(start, self.w, end, w):
            t += self.move_time(start, p, slow_turns and abs(pw - w0) > W_TURN_MIN_DEG)
            start, w0 = p, pw
        return t

    def pick_y(self, pick, w):
        """Belt y the gripper centre goes to for this object at W w: its y_mm (clamped to the belt),
        moved away from a wall until the gripper's outline fits between the walls (Walls.room). None
        when that would be more than EDGE_SHIFT_MAX_MM off the object's midpoint."""
        y_mm = min(BELT_WIDTH_MM, max(0.0, pick["y_mm"]))
        y = float(self.cal.to_robot(self.cal.line_mm, y_mm)[1])
        lo, hi = self.walls.room(w)
        lo, hi = lo + 0.5, hi - 0.5   # so the G-code's rounded Y and W are still inside
        moved = min(hi, max(lo, y))
        if lo > hi or abs(moved - y) > EDGE_SHIFT_MAX_MM:
            return None
        return float(self.cal.to_belt(0.0, moved)[1])

    def above(self, x_mm, y_mm, mm):
        """Robot (X, Y, Z) `mm` above the belt surface at belt (x, y), no higher than home."""
        x, y = self.cal.to_robot(x_mm, y_mm)
        return float(x), float(y), min(ctl.HOME_POS[2], self.cal.z_at(x, y) + mm)

    def goto(self, x_mm, y_mm, mm, w=None, feed=ctl.FEED):
        return self.goto_xyz(*self.above(x_mm, y_mm, mm), w, feed)

    def measure_close(self):
        att = self.c.att
        if not isinstance(att, ctl.FingerGripper):
            return
        if isinstance(att, ctl.PneumaticGripper):
            # grab() only sleeps CLOSE_S (no feedback), so closing it would measure nothing (operator
            # 2026-11-17: skip the extra close/open at the start)
            self.close_s = att.CLOSE_S
            print(f"  gripper close takes {self.close_s:.2f} s (CLOSE_S, not measured)")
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
        if rc.ask_yes("Have the gripper fingers been swapped since the last run?", False):
            reset_height(self.c, self.cal)   # in the belt middle, straight down and up: clear of the walls
        else:
            print("  using the saved heights")
        print("  no walls: straight moves, throwing out at the grip X")
        self.walls = Walls(self.cal, self.has_walls)   # rebuilt: reset_height may have moved the heights
        self.radius = reach_radius(self.cal)
        if self.cal.reach(BELT_WIDTH_MM / 2, self.radius) is None:
            raise SystemExit("! the belt middle is outside the robot's reach")
        lo, hi = self.walls.room(0.0)
        if lo > hi:
            raise SystemExit(f"! the gripper (TOOL_ACROSS_MM {TOOL_ACROSS_MM:.0f}) doesn't fit between the walls")
        self.check_start()

    def check_start(self):
        """Start check: fingertips over the inner face of each wall (outer edge first), WALL_OVER_MM
        above its top, then CHECK_ABOVE_MM above the middle touch, CHECK_PAUSE_S each, so the operator
        sees the calibration still fits. Asks and changes nothing. The fingers never go below the
        walls' top near them: the robot goes down only over the middle. Without walls it goes
        CHECK_ABOVE_MM above each edge touch too."""
        if isinstance(self.c.att, ctl.FingerGripper):
            self.c.att.close_to(JOG_CLOSE)
        walls = self.walls
        print(f"Start check against the calibration from {self.cal.made}:")
        for name, (x, y, z) in self.cal.edges():
            if not walls.present:
                print(f"  {name} X{x:.1f} Y{y:.1f} Z{z + CHECK_ABOVE_MM:.1f}, tips {CHECK_ABOVE_MM:.0f} mm above the belt")
                self.goto_xyz(x, y, z + CHECK_ABOVE_MM, 0.0)
                time.sleep(CHECK_PAUSE_S)
                continue
            face = walls.face_near(y)
            print(f"  over the wall at the {name}: X{x:.1f} Y{face:.1f} Z{walls.over_z:.1f}, tips {WALL_OVER_MM:.0f} mm"
                  f" above the wall top, right over its inner face")
            self.goto_xyz(x, face, walls.over_z, 0.0)
            time.sleep(CHECK_PAUSE_S)
        x, y, z = self.cal.middle()
        print(f"  belt middle X{x:.1f} Y{y:.1f} Z{z + CHECK_ABOVE_MM:.1f}, tips {CHECK_ABOVE_MM:.0f} mm above the belt")
        self.goto_xyz(x, y, z + CHECK_ABOVE_MM, 0.0)
        time.sleep(CHECK_PAUSE_S)
        print("  if that was off, Ctrl-C and rerun python3 robot_calibration.py (or fix WALL_* in belt_pick.py)")

    def wait_point(self):
        """Waiting point, robot (X, Y, Z): HOVER_MM above the belt middle, PICK_INSIDE_MM inside the
        upstream edge of the reach (between the walls, below their top)."""
        x_in, _ = self.cal.reach(BELT_WIDTH_MM / 2, self.radius)
        return self.above(x_in + PICK_INSIDE_MM, BELT_WIDTH_MM / 2, self.hover_mm)

    def wait_pose(self):
        """To the waiting point (wait_point) at DROP_FEED, over the walls first when outside them (route)."""
        self.goto_xyz(*self.wait_point(), 0.0 if ROTATE else self.w, DROP_FEED)
        self.prepare_gripper()
        self.gripper_ready()

    def prepare_gripper(self, fraction=PRECLOSE):
        """In a thread: wait for the drop's opening (and its speed / acc reset), then close the
        gripper to `fraction` (PRECLOSE; 0 = fully open, None = leave it). Started as the robot leaves
        the drop spot, so it runs during the move; gripper_ready joins it."""
        opening, self.opening = self.opening, None

        def prepare():
            if opening:
                opening.join()
            if isinstance(self.c.att, ctl.FingerGripper) and fraction is not None:
                self.c.att.close_to(fraction)
        self.preparing = threading.Thread(target=prepare, daemon=True)
        self.preparing.start()

    def gripper_ready(self):
        if self.preparing:
            self.preparing.join()
            self.preparing = None

    def move_time(self, start, end, turns=False):
        """Estimated seconds for a G01 from robot (X, Y, Z) start to end: MOVE_FIXED_S + distance /
        MOVE_MM_S, slower by W_TURN_FEED when it turns W. Placeholders, not measured."""
        t = MOVE_FIXED_S + math.dist(start, end) / MOVE_MM_S
        return t / W_TURN_FEED if turns else t

    def plan_hover(self, pick, speed, now=None, start=None):
        """Where to wait for this object: (belt x of the hover spot, the object's y_mm), the
        earliest spot inside the reach that the robot, moving from `start` (robot X, Y, Z; default
        where it is), reaches SETTLE_S before the object's midpoint does. None when there is none:
        outside the reach, too close to a wall (pick_y), or the object gets past the last spot from
        which the robot can still follow it through the grip. The y is pick_y's, and the move time is
        along the route over the walls when the robot is outside them (after a drop). Belt x in mm
        along the travel, times are unix s."""
        now = time.time() if now is None else now
        w = self.target_w(pick)
        y_mm = self.pick_y(pick, w)
        span = None if y_mm is None else self.cal.reach(y_mm, self.radius)
        if span is None or speed <= 0:
            return None
        x_in, x_out = span
        follow_s = DESCEND_S + self.close_s + CLOSE_EXTRA_S
        x_last = x_out - speed * follow_s
        t_pick, line = pick["t_pick"], pick["line"]
        x_now = line + speed * (now - t_pick)
        start = start or self.c.pos or self.wait_point()
        x = max(x_in + PICK_INSIDE_MM, x_now)
        while x <= x_last:
            arrive = now + self.route_time(start, self.above(x, y_mm, self.hover_mm), w, slow_turns=False) + SETTLE_S
            if arrive <= t_pick + (x - line) / speed:
                return x, y_mm
            x += PLAN_STEP_MM
        return None

    def choose(self, done):
        """The first object in /pick (earliest first, crossed ones too) not in `done` that
        plan_hover finds a spot for: (pick, speed, hover x) or (None, None, None). Objects past the
        reach go into `done`, since they can't come back. With none, self.idle says why when that
        isn't simply an empty belt (run prints it when it changes)."""
        self.idle = None
        data = fetch()
        if not data:
            self.idle = "the tracker (live.py /pick) doesn't answer"
            return None, None, None
        if not data.get("speed_mm_s"):
            if data.get("picks"):
                self.idle = f"no belt speed from the tracker yet ({len(data['picks'])} object(s) listed)"
            return None, None, None
        speed = data["speed_mm_s"]
        for pick in data["picks"]:
            if pick["id"] in done:
                continue
            if pick.get("grip_status") == "pending":
                pick["line"] = data["pick_line_mm"]
                x_now = pick["line"] + speed * (time.time() - pick["t_pick"])
                span = self.cal.reach(min(BELT_WIDTH_MM, max(0.0, pick["y_mm"])), self.radius)
                if span is not None and x_now > span[1]:
                    print(f"id {pick['id']}: grip point still not worked out when it left the reach, skipped")
                    done.add(pick["id"])
                else:
                    self.idle = f"id {pick['id']}: waiting for its grip point"
                continue
            if grip_wait(pick, done):
                continue
            pick["line"] = data["pick_line_mm"]
            if self.pick_y(pick, self.target_w(pick)) is None:
                print(f"id {pick['id']}: y {pick['y_mm']:.0f} mm is too close to a wall for the gripper, skipped")
                done.add(pick["id"])
                continue
            plan = self.plan_hover(pick, speed)
            if plan is not None:
                return pick, speed, plan[0]
            # From right above its spot it would still be too late: it can't be caught any more.
            if self.plan_hover(pick, speed, start=self.above(pick["line"] + speed * (time.time() - pick["t_pick"]),
                                                             pick["y_mm"], self.hover_mm)) is None:
                print(f"id {pick['id']}: past or outside the reach, skipped")
                done.add(pick["id"])
        return None, None, None

    def target_w(self, pick):
        if not ROTATE or pick.get("angle_deg") is None:
            return self.w
        return self.cal.w_for(pick["angle_deg"])

    def run(self):
        """Pick the next catchable object straight after each drop; go to the waiting point only
        when there is none."""
        done = set()
        print("Waiting for cutlery. Ctrl-C stops.")
        self.wait_pose()
        waiting = True
        idle = None
        while True:
            pick, speed, x = self.choose(done)
            if self.idle != idle:   # why nothing is picked, printed when it changes
                idle = self.idle
                if idle:
                    print(f"  {time.strftime('%H:%M:%S')} not picking: {idle}")
            if pick is None:
                if not waiting:
                    self.wait_pose()
                    waiting = True
                time.sleep(POLL_S)
                continue
            done.add(pick["id"])
            if not waiting:
                print("  straight on from the drop")
            waiting = False
            if self.pick(pick, speed, x):
                self.drop()

    def pick(self, pick, speed, x=None):
        """Come down onto the object's midpoint moving with the belt, close while following, lift.
        Positions are belt x (mm along the travel) at pick_y (the object's y_mm, moved away from a
        wall when the gripper wouldn't fit). `x`: the hover spot from plan_hover (planned here when
        None). With walls it ends at Walls.lift_point, ready to cross them to the drop; without, it
        stays at the grip and drop throws straight from there."""
        w = self.target_w(pick)
        y_mm = self.pick_y(pick, w)
        if y_mm is None:
            print(f"id {pick['id']}: y {pick['y_mm']:.0f} mm is too close to a wall for the gripper, skipped")
            return False
        span = self.cal.reach(y_mm, self.radius)
        if span is None or speed <= 0:
            print(f"id {pick['id']}: y {y_mm:.0f} mm is outside the reach, skipped")
            return False
        _, x_out = span
        if x is None:
            plan = self.plan_hover(pick, speed)
            if plan is None:
                print(f"id {pick['id']}: can't be there in time, skipped")
                return False
            x = plan[0]
        t_pick, line = pick["t_pick"], pick["line"]

        def x_at(t):
            return line + speed * (t - t_pick)

        def t_at(x):
            return t_pick + (x - line) / speed

        follow_s = DESCEND_S + self.close_s + CLOSE_EXTRA_S   # time moving with the object
        angle = "-" if pick.get("angle_deg") is None else f"{pick['angle_deg']:.0f}"
        off_mid = abs(y_mm - min(BELT_WIDTH_MM, max(0.0, pick["y_mm"]))) > 0.5
        wide = pick.get("thin") is False
        shifted = f" (gripping at y {y_mm:.0f}, off the wall, fully open)" if off_mid else ""
        width = f", grip {pick['width_mm']:.0f} mm wide{' (fully open)' if wide else ''}" if "width_mm" in pick else ""
        if "conf" in pick:
            width += f", conf {pick['conf']:.2f} over {pick.get('detections', 0)} detections"
        print(f"id {pick['id']}: y {pick['y_mm']:.0f} mm{shifted}{width}, angle {angle} -> W{w:.0f}, "
              f"belt {speed:.0f} mm/s, pick line in {t_pick - time.time():.2f} s")

        # Wait above where the grip point will be, moving there in time (further along if late).
        # Finishes the last drop's opening and pre-closes during the move. Off the grip point, or on a
        # wide grip, it stays fully open instead, so no finger comes down on the object.
        self.prepare_gripper(approach_close(pick, off_mid))
        late = False
        while True:
            if late:   # the plan's move time was too short: CATCH_S ahead of the object
                x = max(x, x_at(time.time() + CATCH_S))
            late = True
            if x + speed * follow_s > x_out:
                self.gripper_ready()
                print("  past the reach, skipped")
                return False
            target = self.above(x, y_mm, self.hover_mm)
            estimate = self.route_time(self.c.pos or target, target, w, slow_turns=False)
            t0 = time.time()
            self.goto_xyz(*target, w, ctl.FEED, slow_turns=False)   # F900 even when turning (operator 2026-11-16)
            print(f"  to hover over belt x {x:.0f}: estimated {estimate:.2f} s, took {time.time() - t0:.2f} s")
            t_pick, speed = refresh(pick, t_pick, speed)
            if time.time() <= t_at(x):
                break
            print(f"  late by {time.time() - t_at(x):.2f} s at belt x {x:.0f}, picking further along")
        self.gripper_ready()
        while time.time() < t_at(x):
            time.sleep(0.002)
            if t_at(x) - time.time() > 0.2:
                t_pick, speed = refresh(pick, t_pick, speed)

        # Down onto the midpoint while moving with it, then follow it while the gripper closes.
        start_late = time.time() - t_at(x)
        x_down = x + speed * DESCEND_S
        down = self.above(x_down, y_mm, GRIP_ABOVE_MM)
        self.goto_xyz(*down, w, DESCEND_FEED)
        if self.reply:
            print(f"  robot on the way down to X{down[0]:.0f} Y{down[1]:.0f} Z{down[2]:.1f}: {self.reply}")
        # Always drop afterwards: grab() reported "nothing gripped" on picks that held the object.
        closing = threading.Thread(target=self.c.att.grab)
        closing.start()
        x_closed = x_down + speed * (self.close_s + CLOSE_EXTRA_S)
        self.goto(x_closed, y_mm, GRIP_ABOVE_MM, w, speed * self.cal.scale)
        closing.join()
        print(f"  started {start_late:+.2f} s from the midpoint's arrival, closed following belt x {x_down:.0f} -> {x_closed:.0f}")
        if not self.walls.present:
            return True   # drop throws straight across from here
        # Straight up to the robot's top and toward the drop spot, crossing the wall up there, still holding.
        lift = self.walls.lift_point(self.above(x_closed, y_mm, GRIP_ABOVE_MM), self.cal.drop[:2], w)
        self.goto_xyz(*lift, w, DROP_FEED)
        return True

    def drop(self):
        """One straight G01 to Walls.drop_point (the drop spot's X Y, as high as it is reachable),
        opening on the way so the moving gripper throws the piece out: the opening starts in a timer
        thread Walls.open_delay after the move is sent (DROP_EARLY_S before the estimated arrival, never
        before DROP_PAST_WALL_MM past the wall). drop returns on the move's Ok; prepare_gripper joins
        the opening. From an unknown position or below over_z it opens at the drop spot instead.
        Without walls: from the grip, straight across to the drop spot's Y at the grip's X
        (THROW_ABOVE_MM over the belt), opening DROP_EARLY_S before arrival, not before
        DROP_PAST_WALL_MM past the belt edge."""
        t0 = time.time()
        x, y = self.cal.drop[:2]
        if not self.walls.present and self.c.pos:
            x = self.c.pos[0]
        drop = self.walls.drop_point((x, y))
        x = drop[0]
        high = self.c.pos and (not self.walls.present or self.c.pos[2] >= self.walls.over_z - 1e-6)
        start = self.c.pos if high else None
        delay = start and self.walls.open_delay(start, drop, self.move_time(start, drop))
        if start:
            self.opening = threading.Timer(delay, release_fast, args=(self.c.att,))
            self.opening.daemon = True
            self.opening.start()
        self.goto_xyz(*drop, feed=DROP_FEED)
        for line in self.reply:
            print(f"  robot: {line}")
        if not start:
            release_fast(self.c.att)
        how = f"opening {delay:.2f} s after the start" if start else "opened there"
        print(f"  to drop-off X{x:.0f} Y{y:.0f} Z{drop[2]:.0f} took {time.time() - t0:.2f} s, {how}")


def set_servo_acc(att, acc):
    """Write the acceleration register (x100 counts/s^2) of both gripper servos."""
    from gripper_v2_control import R_ACC   # ~/gripper is on sys.path once ServoGripper exists
    with att.lock:
        for i in att.g.ids:
            att.g.bus.write(i, R_ACC, [acc])


def release_fast(att):
    """Open the gripper at the drop. A servo gripper opens at DROP_OPEN x SERVO_MAX_SPEED with
    acceleration DROP_ACC, both put back to Gripper.speed / SERVO_ACC after the one release;
    others open as usual."""
    if not isinstance(att, ctl.ServoGripper):
        att.release()
        return
    old, att.g.speed = att.g.speed, round(DROP_OPEN * SERVO_MAX_SPEED)
    try:
        set_servo_acc(att, DROP_ACC)
        att.release()
    finally:
        att.g.speed = old
        set_servo_acc(att, SERVO_ACC)


def fetch():
    try:
        with urllib.request.urlopen(PICK_URL, timeout=0.3) as r:
            return json.load(r)
    except (OSError, ValueError):
        return None


def approach_close(pick, off_mid):
    """How far the gripper is pre-closed coming down onto `pick` (prepare_gripper's fraction):
    PRECLOSE, but fully open (0.0) when gripping off the grip point (next to a wall) or on a wide grip
    (grip.py's thin False: more than THIN_MM between the fingers), where the pre-closed fingers
    could land on the object. PRECLOSE 0.3 of the closing range is assumed to leave more than
    THIN_MM 25 + 2 x 8 mm between the claws (about 43 mm if the gap shrinks linearly; unmeasured)."""
    if PRECLOSE and (off_mid or pick.get("thin") is False):
        return 0.0
    return PRECLOSE


def grip_wait(pick, done):
    """True when this /pick entry must not be taken now: its grip point is still being worked out
    ("pending", look again later), it has none ("none"), or its mean detection confidence is below
    PICK_MIN_CONF (both put in `done`, printed once). Entries
    without grip_status (a tracker without outlines) are taken at their centre."""
    if PICK_MIN_CONF is not None and pick.get("conf", 1.0) < PICK_MIN_CONF:
        if pick["id"] not in done:
            print(f"id {pick['id']}: detection confidence {pick['conf']:.2f} below {PICK_MIN_CONF}, skipped")
            done.add(pick["id"])
        return True
    status = pick.get("grip_status", "ok")
    if status == "pending":
        return True
    if status == "none":
        if pick["id"] not in done:
            print(f"id {pick['id']}: no grip point (no section fits between the fingers), skipped")
            done.add(pick["id"])
        return True
    return False


def next_pick(done):
    """The next object not in `done` that hasn't reached the pick line, and the belt speed
    (belt_follow.py; belt_pick.py uses Picker.choose, which also takes crossed objects).
    The pick gets "line": the tracker's pick line in belt mm, which t_pick refers to."""
    data = fetch()
    if not data or not data.get("speed_mm_s"):
        return None, None
    for pick in data["picks"]:
        if pick["id"] not in done and pick["t_pick"] > time.time() and not grip_wait(pick, done):
            pick["line"] = data["pick_line_mm"]
            return pick, data["speed_mm_s"]
    return None, None


def refresh(pick, t_pick, speed):
    """The tracker's newest t_pick and belt speed for this object (old values once it's gone)."""
    data = fetch()
    for p in (data or {}).get("picks", []):
        if p["id"] == pick["id"] and data.get("speed_mm_s"):
            return p["t_pick"], data["speed_mm_s"]
    return t_pick, speed


def connect():
    """Choose the attachment, open the robot, gripper and conveyor ports, G28 (Controller.reference).
    Returns (controller, shutdown); shutdown stops the conveyor, opens the gripper, homes."""
    att = ctl.choose_attachment()
    if isinstance(att, ctl.StepperGripper):
        input("Make sure the gripper is fully OPEN, then press Enter ...")
    conv = ctl.Conveyor()
    robot = ctl.find_devices(att, conv)
    c = ctl.Controller(robot, att, conv)
    c.reference()   # G28 every time, so W_ZERO holds whatever state the robot was left in

    def shutdown():
        for name, stop in (("conveyor stop", lambda: conv.set(0)), ("attachment off", att.off), ("home", c.home)):
            try:
                stop()
            except Exception as e:
                print(f"  ! {name} failed: {e}")
        att.close()
        robot.close()
        if att.ser:
            att.ser.close()
        if conv.ser and conv.ser is not att.ser:
            conv.ser.close()
        print("Bye.")

    return c, shutdown


def main():
    signal.signal(signal.SIGINT, signal.default_int_handler)   # Ctrl-C / STOP button also when started with SIGINT ignored (&)
    status = fetch()
    if status is None:
        print(f"! tracker not answering at {PICK_URL} - start live.py first")
    cal = load_cal(status)
    if cal.drop is None:
        raise SystemExit(f"! {rc.CAL_FILE.name} has no drop spot: run python3 robot_calibration.py")
    c, shutdown = connect()
    p = Picker(c, cal)
    try:
        p.setup()
        speed = ctl.choose_conveyor_speed()
        c.conv.set(speed)
        p.run()
    except KeyboardInterrupt:
        pass
    except RuntimeError as e:
        print(f"! stopped: {e}")
    finally:
        shutdown()


if __name__ == "__main__":
    main()
