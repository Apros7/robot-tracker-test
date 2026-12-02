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
import argparse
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
HOVER_MM = 50.0           # wait this far above the belt surface (operator 2026-11-26: 50, the belt is now at Z -792, so
                          #   80 would be above the robot's top -730; 2026-11-12: 40 was too low, stones)
PRECLOSE = 0.3            # gripper pre-close while waiting (0..1, stepper rounds to 10 %), None = stay open
JOG_CLOSE = 0.9           # gripper this closed while jogging, so the fingertips show the height
APPROACH_FEED = 2500.0        # full Delta X S V5 high-speed urgent approach
APPROACH_ACCEL = 20000        # max crisp acceleration on empty-handed urgent jumps
APPROACH_JERK = 1000000       # fast jerk ramp (Delta X S V5 spec supports up to 1,200,000)
SMOOTH_APPROACH_FEED = 1800.0 # brisk smooth approach when spare time is available
SMOOTH_APPROACH_ACCEL = 11000 # clean mid-accel glide for isolated objects
SMOOTH_APPROACH_JERK = 500000 # smooth jerk for relaxed approaches
WAIT_FEED = 1200.0            # calm return to wait position when belt is empty
WAIT_ACCEL = 6000             # smooth low-jerk return to wait
WAIT_JERK = 320000            # smooth S-curve return to wait
NORMAL_JERK = 750000          # crisp default jerk restored on normal moves
STOP_VEL = 30.0               # Delta X S default start/end velocity (mm/s) for clean stops
APPROACH_MAX_W_DEG_S = 600.0  # matches firmware WF=600 deg/s
APPROACH_LEAD_S = 0.05        # glide right into arrival with minimal hover freeze
DIRECT_INTERCEPT_MAX_S = 0.18 # if arrival is <= this late, dive straight onto live x_down instead of a clunky 2nd hover jump
DESCEND_FEED = 2000.0         # fast descend onto the piece while matching belt speed (E = belt)
DESCEND_ACCEL = 18000         # crisp landing acceleration
DESCEND_JERK = 950000         # fast jerk ramp (~125 ms descend)
DESCEND_S = 0.125             # F2000 A18000 J950k E=belt_speed (~125 ms; 10 ms faster than 0.134 s at A16000)
LOW_HOVER_MM = 38.0           # lower hover when depth confirms no tall stones (<15 mm) -> faster dive!
CLOSE_LEAD_S = 0.0            # NEVER close before touchdown: closing early bumped wide/large pieces off!
CLOSE_EXTRA_S = 0.045         # follow after pneumatic CLOSE_S (normal thin pieces)
LARGE_CLOSE_EXTRA_S = 0.080   # extra seat time on wide (thin=False) or large (>=1800 mm2) pieces so they never slip!
REACH_MARGIN_MM = 10.0    # picks stay this far inside controller.WORKSPACE
PICK_INSIDE_MM = 25.0     # pick this far inside the upstream edge of the reach (extra 25 mm upstream margin for fast belt)
CATCH_S = 0.20            # when late: pick where the object will be this much later
MOVE_MM_S = 2200.0        # estimated mean robot speed of an urgent approach move at F2500 A20000
MOVE_FIXED_S = 0.085      #   plus this fixed accel/decel overhead per approach move
SETTLE_S = 0.02           # be above the spot at least this long before the object's midpoint
PLAN_STEP_MM = 5.0        # plan_hover tries hover spots this far apart along the belt
DROP_FEED = 900.0         # lift after the grip, to the drop spot and back to waiting at this F (with walls)
SERVO_MAX_SPEED = 3073    # ST3215 top speed, counts/s: 45 rpm (0.222 s / 60 deg) @ 12 V datasheet, unverified
DROP_OPEN = 0.9           # servo gripper opens at the drop at this fraction of SERVO_MAX_SPEED
DROP_ACC = 254            # ST3215 acceleration register (x100 counts/s^2, 254 = max) while opening at the drop
SERVO_ACC = 50            # what ~/gripper's Gripper() sets; put back after the drop
POLL_S = 0.02
MIN_OBJ_LENGTH_MM = 40.0  # ignore tiny wires/fragments with longer side < 40 mm AND shorter side < 20 mm
MIN_OBJ_WIDTH_MM = 20.0
PICK_MIN_CONF = None      # skip objects whose mean detection confidence (/pick "conf") is below this; None = off.
                          #   For stones taken for metal: set it once the logged conf of stones vs metal is known
ROTATE = True             # turn W to the object's angle (RobotCal.w_for)
W_TURN_FEED = 0.8         # moves that turn W more than W_TURN_MIN_DEG run at this fraction of their F
W_TURN_MIN_DEG = 1.0
# Side walls along both belt edges (Walls). Below their top + WALL_OVER_MM the gripper's outline stays
# inside them; everything else (drop spot, crossing the belt) happens above that height.
WALL_MM = 75.0            # wall height above the belt surface (the touches)
WALL_INSET_MM = 0.0       # the walls' inner faces are this far inside the belt edges y 0 / y cal.belt_width_mm
WALL_OVER_MM = 21.0       # fingertips cross over the walls this far above their top (15 until 2026-11-16: held
                          #   metal hit the wall). 21 is the most that keeps the drop spot Y 200 in WORKSPACE
WALL_SIDE_MM = 7.0        # below that, the gripper's outline stays this far from the walls' faces
TOOL_ACROSS_MM = gripper_spec.TOOL_ACROSS_MM   # gripper centre to the outside of a fingertip, fully open (39.5)
TOOL_ALONG_MM = gripper_spec.TOOL_ALONG_MM     # half the tool width the other way round (8)
EDGE_SHIFT_MAX_MM = 18.0  # an object nearer a wall is gripped this much off its midpoint at most (fully open), else skipped:
                          #   operator chose 18 (2026-11-10): try and see; 61 mm between the open claw tips (measured) / 2 = 30.5
DROP_EARLY_S = 0.1        # open this long before the estimated arrival at the drop spot, so the moving gripper
                          #   throws the piece out (operator 2026-11-16); = the pneumatic gripper's OPEN_S 0.1
CROSS_Z = ctl.HOME_POS[2]  # the lift after a grip crosses the wall at the robot's top (home, -730; operator 2026-11-16)
DROP_PAST_WALL_MM = 30.0  # but never before the gripper centre is (estimated) this far past the wall face
                          #   (past the belt edge without walls)
WAIT_ABOVE_MM = HOVER_MM + 80.0  # waiting position height above belt (+80 mm over HOVER_MM for tall stone clearance)
THROW_ABOVE_MM = 123.0    # without walls: throw this far above the highest belt touch (Z -790 = full 300 mm sideways reach)
THROW_BACK_X_MM = 30.0    # without walls: stay at least this far toward the camera from Home (0)
THROW_CAMERA_X_MM = 100.0 # without walls: throw X stays between THROW_BACK_X_MM and this far toward the camera
THROW_Y_MM = 280.0        # without walls: symmetric left/right throw Y at Z -790 (leaves room for X=-100 inside 300 mm circle)
THROW_OPP_Y_MM = 240.0    # opposite-side throw target |Y| (saves 80 mm empty-air round-trip; piece leaves at Y~+110 at 2.4 m/s -> lands +420!)
THROW_FEED = 2500.0       # full Delta X S V5 throw whip
THROW_ACCEL = 20000       # max crisp throw acceleration
NORMAL_ACCEL = 9000       # restored inline on the next move after a throw (no M502 USB reset)
THROW_FIXED_S = 0.115     # F2500 A20000 J1050000 accel/decel time
THROW_MM_S = 2450.0       # cruise speed at F2500 A20000
THROW_EARLY_S = 0.22      # fire valve ~100 ms pneumatic lag + ~120 ms braking margin -> wide open at peak 2.4 m/s!
THROW_MIN_DELAY_S = 0.02  # short same-side throws open right at peak v
THROW_JERK = 1050000        # crisp fast jerk for the Stage 2 throw whip
LIFT_JERK = 900000          # crisp jerk on Stage 1 pull-out lift
LIFT_EXIT_VEL = 400.0       # Stage 1 end velocity -> Stage 2 start velocity (mm/s, seamless pipelined whip!)
FOLLOW_EXIT_VEL = 220.0     # Close-follow end velocity -> Stage 1 start velocity (mm/s, seamless pipelined pull-out!)
SAME_SIDE_MIN_DY_MM = 55.0  # minimum sideways runway (mm) for a same-side throw for clusters
SPIN_AVOID_MIN_DY_MM = 75.0 # minimum runway (mm) to switch sides on isolated picks to avoid a >105 deg wrist spin
SAME_SIDE_HORIZON_S = 3.0   # lookahead window for clustered/edge items (throws straight toward next item's side!)
LIFT_CLEAR_MM = 50.0      # without walls: lift straight up this far before throwing sideways (clears neighbouring stones)
LIFT_MAX_MM = 80.0        # cap adaptive stone-clearance vertical lift here
LIFT_FEED = 1800.0        # fast pull-out lift feed (mm/s)
LIFT_ACCEL = 16000        # fast pull-out lift acceleration (~0.115 s for 50 mm lift)
LIFT_MAX_W_DEG_S = 590.0  # within firmware WF=600 deg/s limit
DIRECT_THROW_MAX_DW_DEG = 35.0  # merge lift+throw into 1 fluid arc when jaws are nearly aligned (|dW|<=35) & no tall stones (<20 mm)
DIRECT_THROW_MAX_STONE_MM = 20.0
# Hybrid edge-push test mode (--push-edges): push items super close to either belt edge at +10 mm above belt
PUSH_EDGE_ROBOT_Y_MM = 140.0  # push items with |robot Y| >= 140 mm (~13-14 cm from either belt edge)
PUSH_MAX_ANGLE_DEG = 40.0     # straight elongated items must lie within +-40 deg of belt so sweep hits BROADSIDE!
PUSH_COMPACT_RATIO = 2.2      # round/compact items (length/width <= 2.2) push cleanly at ANY angle
PUSH_MAX_STONE_MM = 18.0      # don't sweep through tall stones (>= 18 mm) — pick & throw over them instead
PUSH_POST_DROP_CLEAR_S = 0.07 # wait this long after previous drop's opening finishes before closing gripper for a push!
PUSH_ABOVE_MM = 5.0           # 5 mm above belt surface (catches flat cutlery while safely clear of belt!)
PUSH_MIN_ABOVE_MM = 3.0       # hard safety minimum clearance above belt
PUSH_HOVER_MM = 50.0          # hover height above belt before diving behind edge item
PUSH_BEHIND_MM = 35.0         # start sweep this far inward of the object's center of mass
PUSH_EDGE_Y_MM = 275.0        # sweep out to +-275 mm edge
PUSH_FEED = 2400.0
PUSH_ACCEL = 18000
PUSH_JERK = 900000
PUSH_DIVE_FEED = 1900.0
PUSH_DIVE_ACCEL = 17000
PUSH_DIVE_S = 0.125           # measured dive_s = 0.126 s
PUSH_SWEEP_FIXED_S = 0.11
PUSH_SWEEP_MM_S = 2000.0
# ------------------------------------------

wrap_w = rc.wrap_w


def throw_move_s(start, drop):
    """Estimated seconds for a Stage 2 throw move (F2000 A15000): trapezoidal on long opposite-side
    throws, triangular (2*sqrt(d/a) + 0.015) on short same-side throws."""
    d = math.dist(start, drop)
    if d <= 0.0:
        return 0.0
    return min(THROW_FIXED_S + d / THROW_MM_S, 2.0 * math.sqrt(d / THROW_ACCEL) + 0.015)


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
    z = cal.z_at(*cal.to_robot(cal.line_mm, cal.belt_width_mm / 2))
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
        faces = [float(cal.to_robot(cal.line_mm, y)[1]) for y in (inset, cal.belt_width_mm - inset)]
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

    def throw_point(self, start, drop, side=None):
        """Without walls: throw to `side` (+1/-1, default OPPOSITE side from start[1]) at |Y| from
        drop[1], clamping X between THROW_BACK_X_MM and THROW_CAMERA_X_MM toward the camera (never
        behind Home), at THROW_ABOVE_MM over the highest belt touch (capped at CROSS_Z)."""
        y_mag = abs(float(drop[1]))
        if side is None:
            side = (-1.0 if start[1] >= 0.0 else 1.0) if start is not None else (1.0 if float(drop[1]) >= 0.0 else -1.0)
        else:
            side = 1.0 if float(side) >= 0.0 else -1.0
        # When throwing across from the opposite side, THROW_OPP_Y_MM (240 mm) already gives 240..480 mm
        # full-speed runway and saves 80 mm of empty-air travel + return! Same-side throws keep full y_mag.
        if start is not None and (start[1] * side <= 0.0) and y_mag > THROW_OPP_Y_MM:
            y_mag = THROW_OPP_Y_MM
        y = side * y_mag
        cam_sign = -self.cal.downstream_x   # upstream (toward camera) in robot X
        x_lo, x_hi = sorted((cam_sign * THROW_BACK_X_MM, cam_sign * THROW_CAMERA_X_MM))
        x = float(start[0]) if start is not None else 0.0
        x = min(x_hi, max(x_lo, x))
        return self.drop_point((x, y))

    def throw_w_for(self, pick_w, start_y, drop_y, pick=None):
        """Target W (+90 or -90) for a sideways throw along Y: jaws sit along X (out of the Y
        throw path). When pick has heavy_side (+1/-1) and angle_deg, choose whichever of
        +90 / -90 points the bulky/heavy end OUTWARD toward drop_y so it never has to pass
        through the opening jaws. Otherwise pick the shorter turn from pick_w."""
        heavy = (pick or {}).get("heavy_side")
        angle = (pick or {}).get("angle_deg")
        fallback = 90.0 if pick_w >= 0.0 else -90.0
        if not heavy or angle is None or drop_y == start_y:
            return fallback
        a = math.radians(float(angle))
        hx_b = float(heavy) * math.cos(a)
        hy_b = float(heavy) * math.sin(a)
        sx = 1.0 if self.cal.downstream_x >= 0.0 else -1.0
        sy = 1.0 if self.cal.y_edges[1] >= self.cal.y_edges[0] else -1.0
        ux, uy = sx * hx_b, sy * hy_b
        # Physical CCW rotation in robot (X, Y) per +dW:
        rot_sign = 1.0 if (self.cal.w_sign * sx * sy) >= 0.0 else -1.0
        throw_dir = 1.0 if drop_y > start_y else -1.0
        best_w, best_score = fallback, -2.0
        for cand_w in (90.0, -90.0):
            dtheta = math.radians(rot_sign * (cand_w - pick_w))
            uy_after = ux * math.sin(dtheta) + uy * math.cos(dtheta)
            score = throw_dir * uy_after
            if score > best_score + 1e-6:
                best_w, best_score = cand_w, score
        return best_w

    def drop_point(self, drop):
        """Robot (X, Y, Z) the gripper throws from: the drop spot's X Y at the highest Z, from CROSS_Z
        down to over_z in 0.5 steps, where controller.WORKSPACE reaches it (its Z doesn't matter, the
        piece falls from there; the saved drop Z is not used). RuntimeError when not even over_z does.
        Without walls: X Y at THROW_ABOVE_MM over the highest belt touch (capped at CROSS_Z), X pulled
        toward 0 (1 mm steps) until it is reachable."""
        if not self.present:
            belt_top = self.top - WALL_MM
            z = min(CROSS_Z, max(belt_top + HOVER_MM, min(-790.0, belt_top + THROW_ABOVE_MM)))
            x, y = float(drop[0]), float(drop[1])
            while not ctl.reachable(x, y, z) and abs(x) > 0.0:
                x = math.copysign(max(0.0, abs(x) - 1.0), x)
            while not ctl.reachable(x, y, z) and abs(y) > 0.0:
                y = math.copysign(max(0.0, abs(y) - 1.0), y)
            if not ctl.reachable(x, y, z):
                raise RuntimeError(f"drop Y{drop[1]:.0f} is out of reach at Z{z:.0f}")
            return x, y, z
        z = CROSS_Z
        while z >= self.over_z - 1e-6:
            if ctl.reachable(drop[0], drop[1], z):
                return float(drop[0]), float(drop[1]), z
            z -= 0.5
        raise RuntimeError(f"drop spot X{drop[0]:.0f} Y{drop[1]:.0f} is out of reach over the walls (Z{self.over_z:.0f})")

    def open_delay(self, start, drop, move_s):
        """Seconds after sending the straight move start -> drop (robot X, Y, Z above the walls,
        estimated to take move_s) to start opening the gripper.
        With walls: DROP_EARLY_S before arrival, never before DROP_PAST_WALL_MM past the wall face.
        Without walls: THROW_EARLY_S before arrival (at least THROW_MIN_DELAY_S after start) so the
        pneumatic fingers open while the arm is still at peak sideways speed and fling the piece out."""
        if not self.present:
            return min(move_s, max(THROW_MIN_DELAY_S, move_s - THROW_EARLY_S))
        if drop[1] > self.hi:
            y_open = self.hi + DROP_PAST_WALL_MM
        elif drop[1] < self.lo:
            y_open = self.lo - DROP_PAST_WALL_MM
        else:
            return move_s
        f = (y_open - start[1]) / (drop[1] - start[1]) if drop[1] != start[1] else 1.0
        return min(move_s, max(move_s - DROP_EARLY_S, move_s * min(1.0, max(0.0, f))))


def send(c, x, y, z, w, feed=ctl.FEED, accel=None, jerk=None, start_v=None, end_v=None):
    """Straight G01 to robot X, Y, Z (robot units), program W (degrees, 0 = cable-neutral, sent as
    controller.robot_w). Optional A (accel), J (S-curve jerk), S (start vel), E (end vel) are
    clamped safely (S, E <= feed). Raises RuntimeError without sending if unreachable or refused."""
    try:
        robot_w = ctl.robot_w(w)
    except ValueError as e:
        raise RuntimeError(str(e)) from None
    if not ctl.reachable(x, y, z):
        raise RuntimeError(f"X{x:.0f} Y{y:.0f} Z{z:.0f} is outside the working space"
                           f" (radius {ctl.max_radius(z):.0f} at that height), not sent")
    extras = []
    if accel is not None:
        extras.append(f"A{int(accel)}")
    if jerk is not None:
        extras.append(f"J{int(jerk)}")
    if start_v is not None:
        extras.append(f"S{min(float(feed), max(10.0, float(start_v))):.0f}")
    if end_v is not None:
        extras.append(f"E{min(float(feed), max(10.0, float(end_v))):.0f}")
    extra_str = (" " + " ".join(extras)) if extras else ""
    ok, reply = c.robot_cmd(f"G01 X{x:.2f} Y{y:.2f} Z{z:.2f} W{robot_w:.1f} F{feed:.1f}{extra_str}")
    if not ok:
        c.pos = None
        raise RuntimeError(f"robot did not do X{x:.0f} Y{y:.0f} Z{z:.0f}: {reply or 'no Ok'}")
    c.pos, c.at_home = (x, y, z), False
    return reply


def format_g01(x, y, z, w, feed=ctl.FEED, accel=None, jerk=None, start_v=None, end_v=None):
    """Validate and format a single G01 line (raises RuntimeError if unreachable or W out of range)."""
    try:
        robot_w = ctl.robot_w(w)
    except ValueError as e:
        raise RuntimeError(str(e)) from None
    if not ctl.reachable(x, y, z):
        raise RuntimeError(f"X{x:.0f} Y{y:.0f} Z{z:.0f} is outside the working space"
                           f" (radius {ctl.max_radius(z):.0f} at that height), not sent")
    extras = []
    if accel is not None:
        extras.append(f"A{int(accel)}")
    if jerk is not None:
        extras.append(f"J{int(jerk)}")
    if start_v is not None:
        extras.append(f"S{min(float(feed), max(10.0, float(start_v))):.0f}")
    if end_v is not None:
        extras.append(f"E{min(float(feed), max(10.0, float(end_v))):.0f}")
    extra_str = (" " + " ".join(extras)) if extras else ""
    return f"G01 X{x:.2f} Y{y:.2f} Z{z:.2f} W{robot_w:.1f} F{feed:.1f}{extra_str}"


def send_batch(c, moves, on_each=None):
    """Pipeline multiple validated G01 moves [(x, y, z, w, feed, accel, jerk, start_v, end_v), ...]
    into Delta X S's queue so consecutive moves flow with zero USB pause & true E->S velocity blending!
    Falls back to sequential robot_cmd() on mock controllers without robot_cmds()."""
    cmds = []
    rounded = []
    for (x, y, z, w, feed, accel, jerk, start_v, end_v) in moves:
        rx, ry, rz = (round(float(v), 2) for v in (x, y, z))
        rw = round(ctl.W_ZERO + float(w), 1) - ctl.W_ZERO
        cmds.append(format_g01(rx, ry, rz, rw, feed=feed, accel=accel, jerk=jerk, start_v=start_v, end_v=end_v))
        rounded.append((rx, ry, rz, rw))
    if hasattr(c, "robot_cmds"):
        ok, reply = c.robot_cmds(cmds, on_each=on_each)
        if not ok:
            c.pos = None
            raise RuntimeError(f"robot refused pipelined move: {reply or 'no Ok'}")
        last = rounded[-1]
        c.pos, c.at_home = (last[0], last[1], last[2]), False
        return reply, last[3]
    all_reply = []
    for idx, (cmd, r) in enumerate(zip(cmds, rounded)):
        ok, rep = c.robot_cmd(cmd)
        if not ok:
            c.pos = None
            raise RuntimeError(f"robot did not do X{r[0]:.0f} Y{r[1]:.0f} Z{r[2]:.0f}: {rep or 'no Ok'}")
        c.pos, c.at_home = (r[0], r[1], r[2]), False
        all_reply.extend(rep)
        if on_each is not None:
            on_each(idx)
    return all_reply, rounded[-1][3]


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
    print(f"  (lowest: Z{ctl.Z_MIN:.1f})")
    q = jog_axes(c, pos, "z", z_min=ctl.Z_MIN)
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

    def __init__(self, c, cal, push_edges=False, push_above_mm=PUSH_ABOVE_MM):
        self.c = c
        self.cal = cal
        self.walls = Walls(cal, present=False)   # no walls on the rig since 2026-11-26
        self.has_walls = False
        self.push_edges = bool(push_edges)
        self.push_above_mm = max(PUSH_MIN_ABOVE_MM, float(push_above_mm))
        self.w = 0.0
        self.close_s = 0.0
        self.idle = None           # why choose found nothing (None: nothing on the belt)
        self.reply = []
        self.opening = None        # gripper opening thread started on the way to the drop
        self.preparing = None      # thread finishing that opening and pre-closing, during the move to the next object
        self._restore_accel = False
        self._last_pick = None
        self._gripper_closed_from_push = False

    def goto_xyz(self, x, y, z, w=None, feed=ctl.FEED, slow_turns=True, accel=None,
                 jerk=None, start_v=None, end_v=None):
        """To robot X, Y, Z (see send) by `route`, so off the walls: one straight G01 when that is
        clear. A G01 that turns W runs at W_TURN_FEED x feed unless slow_turns is False."""
        w = self.w if w is None else w
        x, y, z = (round(float(v), 2) for v in (x, y, z))
        w = round(ctl.W_ZERO + w, 1) - ctl.W_ZERO
        if accel is None and self._restore_accel:
            accel = NORMAL_ACCEL
            jerk = NORMAL_JERK if jerk is None else jerk
            start_v = STOP_VEL if start_v is None else start_v
            end_v = STOP_VEL if end_v is None else end_v
            self._restore_accel = False
        for *p, pw in self.route(self.c.pos, self.w, (x, y, z), w):
            f = feed * W_TURN_FEED if slow_turns and abs(pw - self.w) > W_TURN_MIN_DEG else feed
            self.reply = send(self.c, *p, pw, f, accel=accel, jerk=jerk, start_v=start_v, end_v=end_v)
            accel = jerk = start_v = end_v = None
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
        """Estimated seconds along route from robot (X, Y, Z) start at the current W to end at W w.
        Without walls, also accounts for APPROACH_MAX_W_DEG_S wrist rotation cap so plan_hover
        never underestimates big turns and triggers a clunky second hover correction."""
        t, w0 = 0.0, self.w
        for *p, pw in self.route(start, self.w, end, w):
            dw = abs(pw - w0)
            seg_t = self.move_time(start, p, slow_turns and dw > W_TURN_MIN_DEG)
            if not self.walls.present and dw > W_TURN_MIN_DEG:
                seg_t = max(seg_t, dw / APPROACH_MAX_W_DEG_S + 0.04)
            t += seg_t
            start, w0 = p, pw
        return t

    def pick_y(self, pick, w):
        """Belt y the gripper centre goes to for this object at W w: its y_mm (clamped to the belt),
        moved away from a wall until the gripper's outline fits between the walls (Walls.room). None
        when that would be more than EDGE_SHIFT_MAX_MM off the object's midpoint."""
        y_mm = min(self.cal.belt_width_mm, max(0.0, pick["y_mm"]))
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

    def goto(self, x_mm, y_mm, mm, w=None, feed=ctl.FEED, accel=None, jerk=None, start_v=None, end_v=None):
        return self.goto_xyz(*self.above(x_mm, y_mm, mm), w, feed, accel=accel, jerk=jerk, start_v=start_v, end_v=end_v)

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
        cam_sign = -self.cal.downstream_x
        x_lo, x_hi = sorted((cam_sign * THROW_BACK_X_MM, cam_sign * THROW_CAMERA_X_MM))
        print(f"  no walls: straight moves, throwing left/right (Y +-{abs(self.cal.drop[1]):.0f}, X {x_lo:.0f}..{x_hi:.0f}, +{THROW_ABOVE_MM:.0f} mm above belt)")
        self.walls = Walls(self.cal, self.has_walls)   # rebuilt: reset_height may have moved the heights
        self.radius = reach_radius(self.cal)
        if self.cal.reach(self.cal.belt_width_mm / 2, self.radius) is None:
            raise SystemExit("! the belt middle is outside the robot's reach")
        lo, hi = self.walls.room(0.0)
        if lo > hi:
            raise SystemExit(f"! the gripper (TOOL_ACROSS_MM {TOOL_ACROSS_MM:.0f}) doesn't fit between the walls")
        if rc.ask_yes("Run the start check (edges and belt middle)?", False):
            self.check_start()
        else:
            print("  skipping start check -> going straight to waiting position")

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
        """Waiting point, robot (X, Y, Z): WAIT_ABOVE_MM above the belt middle (+80 mm higher than
        HOVER_MM for tall-stone clearance), PICK_INSIDE_MM inside the upstream edge of the reach
        (X pulled toward 0 if needed so the higher Z stays inside WORKSPACE)."""
        x_in, _ = self.cal.reach(self.cal.belt_width_mm / 2, self.radius)
        h_above = self.hover_mm if self.walls.present else WAIT_ABOVE_MM
        x, y, z = self.above(x_in + PICK_INSIDE_MM, self.cal.belt_width_mm / 2, h_above)
        while not ctl.reachable(x, y, z) and abs(x) > 0.0:
            x = math.copysign(max(0.0, abs(x) - 1.0), x)
        return x, y, z

    def wait_pose(self):
        """To the waiting point (wait_point): APPROACH_FEED/ACCEL without walls, DROP_FEED with walls."""
        target = self.wait_point()
        target_w = 0.0 if ROTATE else self.w
        if not self.walls.present:
            self._restore_accel = True
            self.goto_xyz(*target, target_w, WAIT_FEED, slow_turns=False,
                          accel=WAIT_ACCEL, jerk=WAIT_JERK, start_v=STOP_VEL, end_v=STOP_VEL)
        else:
            self.goto_xyz(*target, target_w, DROP_FEED)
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
        now = time.time()
        candidates = []
        pending_items = []
        for pick in data["picks"]:
            if pick["id"] in done:
                continue
            if pick.get("grip_status") == "pending":
                pick["line"] = data["pick_line_mm"]
                x_now = pick["line"] + speed * (now - pick["t_pick"])
                span = self.cal.reach(min(self.cal.belt_width_mm, max(0.0, pick["y_mm"])), self.radius)
                if span is not None and x_now > span[1]:
                    print(f"id {pick['id']}: grip point still not worked out when it left the reach, skipped")
                    _sort_record_post("event", {"type": "skipped", "id": pick["id"], "reason": "grip_pending_left_reach"})
                    done.add(pick["id"])
                else:
                    self.idle = f"id {pick['id']}: waiting for its grip point"
                    pending_items.append(pick)
                continue
            if grip_wait(pick, done):
                if pick["id"] in done:
                    _sort_record_post("event", {"type": "skipped", "id": pick["id"], "reason": pick.get("grip_status") or "low_conf"})
                continue
            pick["line"] = data["pick_line_mm"]
            if self.pick_y(pick, self.target_w(pick)) is None:
                print(f"id {pick['id']}: y {pick['y_mm']:.0f} mm is too close to a wall for the gripper, skipped")
                _sort_record_post("event", {"type": "skipped", "id": pick["id"], "reason": "too_close_to_wall"})
                done.add(pick["id"])
                continue
            plan = self.plan_hover(pick, speed, now=now)
            if plan is not None:
                candidates.append((pick, plan[0], plan[1]))
                continue
            # From right above its spot it would still be too late: it can't be caught any more.
            if self.plan_hover(pick, speed, now=now, start=self.above(pick["line"] + speed * (now - pick["t_pick"]),
                                                                     pick["y_mm"], self.hover_mm)) is None:
                print(f"id {pick['id']}: past or outside the reach, skipped")
                _sort_record_post("event", {"type": "skipped", "id": pick["id"], "reason": "past_or_outside_reach"})
                done.add(pick["id"])
        if not candidates:
            return None, None, None
        chosen_pick, chosen_x, chosen_y = self._select_by_size(candidates, speed, now)
        # Don't commit to a smaller item while a MUCH bigger item right behind it is finishing its grip (~45 ms)!
        chosen_area = _pick_area(chosen_pick)
        for pend in pending_items:
            if _pick_area(pend) >= max(400.0, chosen_area * BIG_RATIO) and (pend["t_pick"] - now) <= BIG_PENDING_HORIZON_S:
                fin_t, fin_pos = self._best_finish_for(chosen_pick, chosen_x, chosen_y, speed, pend)
                margin = BIG_EDGE_MARGIN_S if self._is_edge_y(pend["y_mm"]) else BIG_PROTECT_MARGIN_S
                if self.plan_hover(pend, speed, now=fin_t + margin, start=fin_pos) is None:
                    if getattr(self, "_big_wait_id", None) != pend["id"]:
                        self._big_wait_id, self._big_wait_since = pend["id"], now
                    if (now - self._big_wait_since) < BIG_PENDING_MAX_WAIT_S:
                        self.idle = f"id {pend['id']}: waiting for its grip point (bigger than id {chosen_pick['id']})"
                        return None, None, None
        self._big_wait_id = None
        return chosen_pick, speed, chosen_x

    def _stage1_est_s(self, start_pos, pick_w, throw_w, pick=None):
        """Estimated seconds for Stage 1 vertical lift + W pre-rotation."""
        if start_pos is None or LIFT_CLEAR_MM <= 0:
            return 0.0
        max_st = float((pick or {}).get("max_stone_mm") or 0.0)
        lift_mm = min(LIFT_MAX_MM, max(LIFT_CLEAR_MM, max_st + 15.0))
        lz = min(CROSS_Z, start_pos[2] + lift_mm)
        dz = max(0.0, lz - start_pos[2])
        if dz <= 5.0:
            return 0.0
        dw = abs(throw_w - pick_w) if throw_w is not None else 0.0
        t_z = 2.0 * math.sqrt(dz / LIFT_ACCEL) + 0.015
        t_w = (dw / LIFT_MAX_W_DEG_S + 0.02) if dw > 1.0 else 0.0
        return max(t_z, t_w)

    def _choose_throw_side(self, start, pick_w=None, pick=None, done=None, next_items=None, speed=None, now=None):
        """Pick throw side (+1.0 or -1.0): defaults to opposite side (max runway), but switches to
        the SAME side when there is >= SAME_SIDE_MIN_DY_MM runway AND an upcoming object on that
        side would be missed from the opposite side (or arrives within SAME_SIDE_HORIZON_S)."""
        if start is None:
            return 1.0 if float(self.cal.drop[1]) >= 0.0 else -1.0
        opp_side = -1.0 if start[1] >= 0.0 else 1.0
        same_side = -opp_side
        drop_same = self.walls.throw_point(start, self.cal.drop, side=same_side)
        if abs(drop_same[1] - start[1]) < SAME_SIDE_MIN_DY_MM:
            return opp_side
        if next_items is None:
            if done is None:
                return opp_side
            data = fetch()
            if not data or not data.get("speed_mm_s"):
                return opp_side
            speed = data["speed_mm_s"]
            line = data["pick_line_mm"]
            next_items = []
            for p in data.get("picks", []):
                if p["id"] in done or p.get("grip_status") == "none":
                    continue
                if PICK_MIN_CONF is not None and p.get("conf", 1.0) < PICK_MIN_CONF:
                    continue
                item = dict(p, line=line)
                next_items.append(item)
        now = time.time() if now is None else now
        pw = self.w if pick_w is None else pick_w
        drop_opp = self.walls.throw_point(start, self.cal.drop, side=opp_side)
        w_opp = self.walls.throw_w_for(pw, start[1], drop_opp[1], pick) if ROTATE else pw
        w_same = self.walls.throw_w_for(pw, start[1], drop_same[1], pick) if ROTATE else pw
        t_opp = now + self._stage1_est_s(start, pw, w_opp, pick) + throw_move_s(start, drop_opp)
        t_same = now + self._stage1_est_s(start, pw, w_same, pick) + throw_move_s(start, drop_same)
        if next_items and speed:
            for nxt in next_items[:3]:
                if nxt.get("line") is None:
                    continue
                plan_same = self.plan_hover(nxt, speed, now=t_same, start=drop_same)
                plan_opp = self.plan_hover(nxt, speed, now=t_opp, start=drop_opp)
                if plan_same is None and plan_opp is None:
                    continue
                # Case 1: one side catches nxt while the other misses -> always pick the catching side!
                if plan_same is not None and plan_opp is None:
                    return same_side
                if plan_opp is not None and plan_same is None:
                    return opp_side
                # Case 2: both catch nxt within lookahead -> throw toward nxt's side (minimizes travel,
                # especially critical when nxt is near a belt edge where reach along X is narrow!)
                if (nxt["t_pick"] - now) <= SAME_SIDE_HORIZON_S:
                    y_nxt_rob = float(self.cal.to_robot(self.cal.line_mm, nxt["y_mm"])[1])
                    nxt_w = self.target_w(nxt)
                    nxt_pos_same = self.above(plan_same[0], plan_same[1], self.hover_mm)
                    nxt_pos_opp = self.above(plan_opp[0], plan_opp[1], self.hover_mm)
                    arr_same = t_same + self.route_time(drop_same, nxt_pos_same, nxt_w, slow_turns=False)
                    arr_opp = t_opp + self.route_time(drop_opp, nxt_pos_opp, nxt_w, slow_turns=False)
                    # Prefer throwing directly toward nxt's side whenever it reaches nxt sooner (or nxt is near that edge)
                    if (y_nxt_rob * same_side > 0.0 and arr_same <= arr_opp + 0.05) or (arr_same + 0.08 < arr_opp):
                        return same_side
                    return opp_side
        # Isolated pick: avoid awkward 110..180 deg spin-in-place lifts when heavy_side naturally
        # faces the same side and that side has >= SPIN_AVOID_MIN_DY_MM (75 mm) of throw runway!
        if (pick or {}).get("heavy_side") and abs(drop_same[1] - start[1]) >= SPIN_AVOID_MIN_DY_MM:
            dw_opp = abs(w_opp - pw)
            dw_same = abs(w_same - pw)
            if dw_opp > 105.0 and dw_same <= 75.0:
                return same_side
        return opp_side

    def _finish_after(self, pick, x_hover, y_mm, speed, side=None):
        """Estimate (unix finish_t, finish robot XYZ) after picking & throwing `pick` from `x_hover`."""
        t_arrive = pick["t_pick"] + (x_hover - pick["line"]) / speed
        follow_s = DESCEND_S + self.close_s + CLOSE_EXTRA_S
        x_closed = x_hover + speed * follow_s
        grip_pos = self.above(x_closed, y_mm, GRIP_ABOVE_MM)
        if not self.walls.present:
            lift_z = min(CROSS_Z, grip_pos[2] + LIFT_CLEAR_MM)
            lift_pos = (grip_pos[0], grip_pos[1], lift_z)
            drop_pt = self.walls.throw_point(lift_pos, self.cal.drop, side=side)
            pw = self.target_w(pick)
            tw = self.walls.throw_w_for(pw, lift_pos[1], drop_pt[1], pick) if ROTATE else pw
            lift_s = self._stage1_est_s(grip_pos, pw, tw, pick)
            throw_s = lift_s + throw_move_s(lift_pos, drop_pt)
        else:
            drop_pt = self.walls.drop_point(self.cal.drop[:2])
            throw_s = self.route_time(grip_pos, drop_pt, self.target_w(pick))
        return t_arrive + follow_s + throw_s, drop_pt

    def _is_edge_y(self, y_mm):
        """True when belt y_mm is near a belt edge (|robot Y| > 150 mm, narrower X reach window)."""
        return abs(float(self.cal.to_robot(self.cal.line_mm, y_mm)[1])) > 150.0

    def _best_finish_for(self, pick, x_hover, y_mm, speed, nxt_pick):
        """Best (finish_t, drop_pos) after picking `pick` across valid throw sides, aimed at catching `nxt_pick`."""
        fin_opp = self._finish_after(pick, x_hover, y_mm, speed)
        if self.walls.present:
            return fin_opp
        x_closed = x_hover + speed * (DESCEND_S + self.close_s + CLOSE_EXTRA_S)
        gp = self.above(x_closed, y_mm, GRIP_ABOVE_MM)
        same_side = 1.0 if gp[1] >= 0.0 else -1.0
        dp_same = self.walls.throw_point(gp, self.cal.drop, side=same_side)
        if abs(dp_same[1] - gp[1]) < SAME_SIDE_MIN_DY_MM:
            return fin_opp
        fin_same = self._finish_after(pick, x_hover, y_mm, speed, side=same_side)
        p_opp = self.plan_hover(nxt_pick, speed, now=fin_opp[0], start=fin_opp[1])
        p_same = self.plan_hover(nxt_pick, speed, now=fin_same[0], start=fin_same[1])
        if p_same is not None and p_opp is None:
            return fin_same
        if p_opp is not None and p_same is None:
            return fin_opp
        if p_same is not None and p_opp is not None:
            w_n = self.target_w(nxt_pick)
            t_s = fin_same[0] + self.route_time(fin_same[1], self.above(p_same[0], p_same[1], self.hover_mm), w_n, slow_turns=False)
            t_o = fin_opp[0] + self.route_time(fin_opp[1], self.above(p_opp[0], p_opp[1], self.hover_mm), w_n, slow_turns=False)
            return fin_same if t_s < t_o else fin_opp
        return fin_same if fin_same[0] < fin_opp[0] else fin_opp

    def _select_by_size(self, candidates, speed, now):
        """Maximize captured weighted area (area**1.35) over the next cluster of items.
        Willingly sacrifices an earlier smaller item when picking it would miss or cut too close
        (within BIG_PROTECT_MARGIN_S / BIG_EDGE_MARGIN_S) to a significantly bigger item behind it."""
        first = candidates[0]
        if len(candidates) == 1:
            return first
        window = candidates[:5]

        def can_follow(prev_cand, nxt_cand):
            fin_t, fin_pos = self._best_finish_for(prev_cand[0], prev_cand[1], prev_cand[2], speed, nxt_cand[0])
            p_a, n_a = _pick_area(prev_cand[0]), _pick_area(nxt_cand[0])
            margin = 0.0
            if n_a >= max(400.0, p_a * BIG_RATIO):
                margin = BIG_EDGE_MARGIN_S if self._is_edge_y(nxt_cand[2]) else BIG_PROTECT_MARGIN_S
            plan = self.plan_hover(nxt_cand[0], speed, now=fin_t + margin, start=fin_pos)
            return (plan is not None), fin_t, fin_pos, plan

        best_cand = first
        best_score = (-1.0, (0.0, 0.0), 0.0)
        for idx, cand in enumerate(window):
            v1 = _pick_value(cand[0])
            best_total = v1
            for j in range(idx + 1, len(window)):
                ok2, _, _, plan2 = can_follow(cand, window[j])
                if not ok2:
                    continue
                v12 = v1 + _pick_value(window[j][0])
                if v12 > best_total:
                    best_total = v12
                for k in range(j + 1, len(window)):
                    ok3, _, _, _ = can_follow((window[j][0], plan2[0], plan2[1]), window[k])
                    if ok3:
                        v123 = v12 + _pick_value(window[k][0])
                        if v123 > best_total:
                            best_total = v123
            score = (round(best_total, 2), _pick_size(cand[0]), -cand[0]["t_pick"])
            if score > best_score:
                best_score = score
                best_cand = cand

        if best_cand[0]["id"] != first[0]["id"]:
            print(f"  prioritizing bigger id {best_cand[0]['id']} ({best_cand[0].get('area_mm2', 0):.0f} mm²) "
                  f"over smaller id {first[0]['id']} ({first[0].get('area_mm2', 0):.0f} mm²): can't safely catch both")
            _sort_record_post("event", {
                "type": "prioritized",
                "chosen_id": best_cand[0]["id"], "chosen_area_mm2": best_cand[0].get("area_mm2"),
                "over_id": first[0]["id"], "over_area_mm2": first[0].get("area_mm2"),
            })
        return best_cand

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
                pending_grip = bool(self.idle and "waiting for its grip point" in self.idle)
                if not waiting and not pending_grip:
                    self.wait_pose()
                    waiting = True
                time.sleep(POLL_S)
                continue
            done.add(pick["id"])
            if not waiting:
                print("  straight on from the drop")
            waiting = False
            if self.should_push_edge(pick):
                self.push_edge(pick, speed, x)
            elif (not self.walls.present and "pick" not in self.__dict__ and "drop" not in self.__dict__):
                self.pick_and_throw(pick, speed, x, done)
            elif self.pick(pick, speed, x):
                self._last_pick = pick
                self._done = done
                self.drop()

    def should_push_edge(self, pick) -> bool:
        """True in --push-edges mode ONLY when the object is:
        1) super close to either belt edge (|robot Y| >= PUSH_EDGE_ROBOT_Y_MM),
        2) clear of tall stones (max_stone_mm < PUSH_MAX_STONE_MM), AND
        3) pushable shape/orientation: either round/compact (elongation <= 2.2 or no axis angle),
           or straight & lying roughly along the belt (|angle_deg| <= 40 deg so sweep hits broadside)
           and sturdy enough (width >= 12 mm or area >= 900 mm2)."""
        if not self.push_edges or self.walls.present:
            return False
        y_use = pick.get("center_y_mm") if pick.get("center_y_mm") is not None else pick["y_mm"]
        y_mm = min(self.cal.belt_width_mm, max(0.0, float(y_use)))
        y_rob = float(self.cal.to_robot(self.cal.line_mm, y_mm)[1])
        if abs(y_rob) < PUSH_EDGE_ROBOT_Y_MM:
            return False
        if float(pick.get("max_stone_mm") or 0.0) >= PUSH_MAX_STONE_MM:
            return False
        angle = pick.get("angle_deg")
        length = float(pick.get("obj_length_mm") or pick.get("length_mm") or 0.0)
        width = float(pick.get("obj_width_mm") or pick.get("width_mm") or 0.0)
        is_compact = (angle is None) or (length > 0.0 and width > 0.0 and (length / max(1.0, width)) <= PUSH_COMPACT_RATIO)
        if is_compact:
            return True
        if abs(float(angle)) > PUSH_MAX_ANGLE_DEG:
            return False
        return (width >= 12.0) or (_pick_area(pick) >= 900.0)

    def plan_push_edge(self, x_down, y_mm, speed):
        """Safe sweep geometry for an edge item aimed through its true center of mass, strictly
        >= self.push_above_mm (5 mm) above belt, leading X by the gap-crossing time t_gap so the
        closed paddle hits DEAD CENTER on the moving piece instead of sweeping behind it!"""
        _, y0_r = self.cal.to_robot(x_down, y_mm)
        edge_side = 1.0 if y0_r >= 0.0 else -1.0
        y_start_r = y0_r - edge_side * PUSH_BEHIND_MM
        y_end_r = edge_side * PUSH_EDGE_Y_MM
        if abs(y_end_r - y_start_r) < 65.0:
            y_start_r = y_end_r - edge_side * 65.0
        gap_mm = abs(y0_r - y_start_r)
        # Time for paddle to cross gap_mm from y_start_r to object center y0_r -> lead start X so impact is dead-center!
        t_gap = math.sqrt(2.0 * gap_mm / PUSH_ACCEL)
        x_start_belt = x_down + speed * t_gap
        x0_r, _ = self.cal.to_robot(x_start_belt, y_mm)

        z_push = min(ctl.HOME_POS[2], max(self.cal.z_at(x0_r, y_start_r), self.cal.z_at(x0_r, y_end_r)) + self.push_above_mm)
        z_hover = min(ctl.HOME_POS[2], z_push + (PUSH_HOVER_MM - self.push_above_mm))
        dy = abs(y_end_r - y_start_r)
        sweep_s = min(PUSH_SWEEP_FIXED_S + dy / PUSH_SWEEP_MM_S, 2.0 * math.sqrt(dy / PUSH_ACCEL) + 0.015)
        x_end_r, _ = self.cal.to_robot(x_start_belt + speed * max(0.0, sweep_s - t_gap), y_mm)
        while not ctl.reachable(x_end_r, y_end_r, z_push) and abs(x_end_r) > 0.0:
            x_end_r = math.copysign(max(0.0, abs(x_end_r) - 2.0), x_end_r)
        start_xyz = (float(x0_r), float(y_start_r), float(z_push))
        end_xyz = (float(x_end_r), float(y_end_r), float(z_push))
        hover_xyz = (float(x0_r), float(y_start_r), float(z_hover))
        if not (ctl.reachable(*start_xyz) and ctl.reachable(*end_xyz) and ctl.reachable(*hover_xyz)):
            return None
        return {"hover_xyz": hover_xyz, "start_xyz": start_xyz, "end_xyz": end_xyz,
                "sweep_s": sweep_s, "edge_side": edge_side, "z_push": z_push}

    def push_edge(self, pick, speed, x_hover):
        """Push a near-edge item off the belt through its CENTER OF MASS at +5 mm above belt (W = 0),
        pipelining [Dive, Sweep, Lift] into ONE unbroken fluid motion!"""
        line = pick["line"]
        # Use object's TRUE center of mass (not handle grip point!) so pushing doesn't spin the piece!
        t_pick = float(pick.get("center_t_pick") or pick["t_pick"])
        y_mm = min(self.cal.belt_width_mm, max(0.0, float(pick.get("center_y_mm") if pick.get("center_y_mm") is not None else pick["y_mm"])))
        if speed <= 0:
            return False

        def t_at(x):
            return t_pick + (x - line) / speed

        def x_at(t):
            return line + speed * (t - t_pick)

        plan0 = self.plan_push_edge(x_hover + speed * PUSH_DIVE_S, y_mm, speed)
        if plan0 is None:
            return self.pick(pick, speed, x_hover) and (setattr(self, "_last_pick", pick) or self.drop() or True)

        if isinstance(self.c.att, ctl.FingerGripper) and not self._gripper_closed_from_push:
            prev_open = self.opening

            def _wait_drop_then_close():
                if prev_open is not None:
                    prev_open.join()
                    time.sleep(PUSH_POST_DROP_CLEAR_S)   # ensure previous thrown piece fully clears jaws!
                self.c.att.grab()

            self.opening = threading.Thread(target=_wait_drop_then_close, daemon=True)
            self.opening.start()
            self._gripper_closed_from_push = True

        # Wait just-in-time before gliding to hover (no 2-second frozen hover pause!)
        xh_r, _ = self.cal.to_robot(x_hover, y_mm)
        hover_pos = (float(xh_r), plan0["start_xyz"][1], plan0["hover_xyz"][2])
        if not ctl.reachable(*hover_pos):
            hover_pos = plan0["hover_xyz"]
        est_app = self.route_time(self.c.pos or hover_pos, hover_pos, 0.0, slow_turns=False)
        while t_at(x_hover) - time.time() > est_app + APPROACH_LEAD_S + 0.06:
            time.sleep(0.025)
            t_pick_n, speed, upd = refresh_full(pick, t_pick, speed)
            if upd is not None:
                t_pick = float(upd.get("center_t_pick") or t_pick_n)
                if upd.get("center_y_mm") is not None:
                    y_mm = min(self.cal.belt_width_mm, max(0.0, float(upd["center_y_mm"])))

        t0 = time.time()
        self._restore_accel = True
        self.goto_xyz(*hover_pos, 0.0, APPROACH_FEED, slow_turns=False,
                      accel=APPROACH_ACCEL, jerk=APPROACH_JERK, start_v=STOP_VEL, end_v=STOP_VEL)
        if self.opening:
            self.opening.join()
            self.opening = None
        while time.time() < t_at(x_hover):
            time.sleep(0.002)

        now_dive = time.time()
        plan = self.plan_push_edge(x_at(now_dive + PUSH_DIVE_S), y_mm, speed)
        if plan is None:
            print(f"id {pick['id']}: live push sweep outside reach, skipped")
            return False

        belt_f = speed * self.cal.scale
        ex, ey, ez = plan["end_xyz"]
        lift_z = min(ctl.HOME_POS[2], ez + (PUSH_HOVER_MM - self.push_above_mm))
        # Pipeline [Dive, Sweep, Lift] into Delta X S queue -> ONE continuous zero-gap arc!
        batch = [
            (*plan["start_xyz"], 0.0, PUSH_DIVE_FEED, PUSH_DIVE_ACCEL, PUSH_JERK, STOP_VEL, min(belt_f, 450.0)),
            (*plan["end_xyz"], 0.0, PUSH_FEED, PUSH_ACCEL, PUSH_JERK, min(belt_f, 450.0), 350.0 if ctl.reachable(ex, ey, lift_z) else STOP_VEL),
        ]
        if ctl.reachable(ex, ey, lift_z):
            batch.append((ex, ey, lift_z, 0.0, APPROACH_FEED, APPROACH_ACCEL, APPROACH_JERK, 350.0, STOP_VEL))
        stamps = [time.time()]
        self._restore_accel = True
        self.reply, self.w = send_batch(self.c, batch, on_each=lambda _i: stamps.append(time.time()))
        dive_s = stamps[1] - stamps[0] if len(stamps) > 1 else 0.0
        push_s = stamps[2] - stamps[1] if len(stamps) > 2 else 0.0
        total_s = time.time() - t0
        side_str = "+Y" if plan["edge_side"] > 0 else "-Y"
        print(f"id {pick['id']}: PUSHED middle off {side_str} edge @ Z{plan['z_push']:.0f} (+{self.push_above_mm:.0f} mm), "
              f"dive {dive_s:.2f} s + sweep {push_s:.2f} s (total {total_s:.2f} s)")
        _sort_record_post("event", {
            "type": "pushed", "id": pick["id"], "y_mm": round(y_mm, 1),
            "area_mm2": pick.get("area_mm2"), "belt_speed_mm_s": round(speed, 1),
            "z_push": round(plan["z_push"], 1), "above_mm": round(self.push_above_mm, 1),
            "edge_side": side_str, "dive_s": round(dive_s, 3), "push_s": round(push_s, 3),
            "took_s": round(total_s, 3),
        })
        return True

    def pick_and_throw(self, pick, speed, x=None, done=None):
        """High-speed continuous 1-batch pipeline (no walls):
        1. Glide to adaptive hover (38 mm when clear of tall stones, 50 mm otherwise).
        2. Send ALL remaining moves [Descend, Close-Follow, (Stage 1 Lift), Stage 2 Throw] in ONE
           pipelined send_batch() -> ZERO stop at touchdown, ZERO stop between Close -> Lift,
           ZERO stop between Lift -> Throw, and ZERO USB round-trip gaps!"""
        w = self.target_w(pick)
        y_mm = self.pick_y(pick, w)
        if y_mm is None:
            return False
        span = self.cal.reach(y_mm, self.radius)
        if span is None or speed <= 0:
            return False
        _, x_out = span
        if x is None:
            plan = self.plan_hover(pick, speed)
            if plan is None:
                return False
            x = plan[0]
        t_pick, line = pick["t_pick"], pick["line"]

        def x_at(t):
            return line + speed * (t - t_pick)

        def t_at(x_):
            return t_pick + (x_ - line) / speed

        is_large_or_wide = (pick.get("thin") is False) or (_pick_area(pick) >= 1800.0)
        close_extra = LARGE_CLOSE_EXTRA_S if is_large_or_wide else CLOSE_EXTRA_S
        follow_s = DESCEND_S + self.close_s + close_extra
        max_st = float(pick.get("max_stone_mm") or 0.0)
        hover_h = LOW_HOVER_MM if ("max_stone_mm" in pick and max_st < 15.0) else self.hover_mm

        off_mid = abs(y_mm - min(self.cal.belt_width_mm, max(0.0, pick["y_mm"]))) > 0.5
        if getattr(self, "_gripper_closed_from_push", False):
            self._gripper_closed_from_push = False
            if isinstance(self.c.att, ctl.FingerGripper):
                self.opening = threading.Thread(target=self.c.att.release, daemon=True)
                self.opening.start()
        self.prepare_gripper(approach_close(pick, off_mid))

        # Wait just-in-time if object is still far upstream while refreshing refined pose
        target_init = self.above(x, y_mm, hover_h)
        est_init = self.route_time(self.c.pos or target_init, target_init, w, slow_turns=False)
        while t_at(x) - time.time() > est_init + APPROACH_LEAD_S + 0.05:
            time.sleep(0.025)
            t_pick, speed, updated = refresh_full(pick, t_pick, speed)
            if updated is not None:
                pick.update(updated)
                w_new = self.target_w(pick)
                y_new = self.pick_y(pick, w_new)
                if y_new is not None:
                    w, y_mm = w_new, y_new
                    sp_new = self.cal.reach(y_mm, self.radius)
                    if sp_new is not None:
                        _, x_out = sp_new
                        x = max(sp_new[0] + PICK_INSIDE_MM, min(x, x_out - speed * follow_s))
                target_init = self.above(x, y_mm, hover_h)
                est_init = self.route_time(self.c.pos or target_init, target_init, w, slow_turns=False)

        # Approach to hover
        late = False
        while True:
            if late:
                x = max(x, x_at(time.time() + CATCH_S))
            late = True
            if x + speed * follow_s > x_out:
                self.gripper_ready()
                print("  past the reach, skipped")
                return False
            target = self.above(x, y_mm, hover_h)
            estimate = self.route_time(self.c.pos or target, target, w, slow_turns=False)
            t0 = time.time()
            dist = math.dist(self.c.pos, target) if self.c.pos else 0.0
            dw = abs(w - self.w)
            spare_s = (t_at(x) - t0) - estimate
            if spare_s >= 0.22:
                base_feed, app_accel, app_jerk = SMOOTH_APPROACH_FEED, SMOOTH_APPROACH_ACCEL, SMOOTH_APPROACH_JERK
            else:
                base_feed, app_accel, app_jerk = APPROACH_FEED, APPROACH_ACCEL, APPROACH_JERK
            app_feed = min(base_feed, dist / (dw / APPROACH_MAX_W_DEG_S)) if (dw > 1.0 and dist > 1.0) else base_feed
            self._restore_accel = True
            self.goto_xyz(*target, w, app_feed, slow_turns=False,
                          accel=app_accel, jerk=app_jerk, start_v=STOP_VEL, end_v=STOP_VEL)
            t_pick, speed = refresh(pick, t_pick, speed)
            now_arr = time.time()
            if now_arr <= t_at(x):
                break
            late_by = now_arr - t_at(x)
            if late_by <= DIRECT_INTERCEPT_MAX_S and x_at(now_arr + follow_s) <= x_out:
                break
            print(f"  late by {late_by:.2f} s at belt x {x:.0f}, picking further along")

        self.gripper_ready()
        while time.time() < t_at(x):
            time.sleep(0.002)

        # Build ONE continuous 3- or 4-segment pipeline: [Descend, Close-Follow, (Stage 1 Lift), Stage 2 Throw]!
        now_dive = time.time()
        start_late = now_dive - t_at(x)
        x_down = x_at(now_dive + DESCEND_S) if start_late > 0.0 else (x + speed * DESCEND_S)
        down = self.above(x_down, y_mm, GRIP_ABOVE_MM)
        x_closed = x_down + speed * (self.close_s + close_extra)
        closed_xyz = self.above(x_closed, y_mm, GRIP_ABOVE_MM)
        belt_f = speed * self.cal.scale

        # Decide throw side & wrist angle BEFORE diving so there is ZERO pause after Close-Follow!
        opp_side = -1.0 if closed_xyz[1] >= 0.0 else 1.0
        chosen_side = self._choose_throw_side(closed_xyz, pick_w=w, pick=pick, done=done)
        throw_side_label = "same" if (chosen_side * opp_side < 0.0) else "opposite"
        drop = self.walls.throw_point(closed_xyz, self.cal.drop, side=chosen_side)
        throw_w = self.walls.throw_w_for(w, closed_xyz[1], drop[1], pick) if ROTATE else w

        dw_total = abs(throw_w - w)
        direct_arc = (
            "max_stone_mm" in pick
            and max_st < DIRECT_THROW_MAX_STONE_MM
            and dw_total <= DIRECT_THROW_MAX_DW_DEG
            and abs(drop[1] - closed_xyz[1]) >= 100.0
        )

        moves = [
            (*down, w, DESCEND_FEED, DESCEND_ACCEL, DESCEND_JERK, STOP_VEL, min(belt_f, 450.0)),
            (*closed_xyz, w, belt_f, NORMAL_ACCEL, NORMAL_JERK, min(belt_f, 450.0), FOLLOW_EXIT_VEL),
        ]
        s1_idx = None
        if not direct_arc and LIFT_CLEAR_MM > 0:
            lift_mm = min(LIFT_MAX_MM, max(LIFT_CLEAR_MM, max_st + 15.0))
            lx, ly, lz = closed_xyz[0], closed_xyz[1], min(CROSS_Z, closed_xyz[2] + lift_mm)
            if "max_stone_mm" in pick and max_st < 15.0 and abs(drop[1] - ly) > 90.0:
                cand_x = lx + 0.25 * (drop[0] - lx)
                cand_y = ly + math.copysign(min(30.0, 0.15 * abs(drop[1] - ly)), drop[1] - ly)
                if ctl.reachable(cand_x, cand_y, lz):
                    lx, ly = cand_x, cand_y
            if lz > closed_xyz[2] + 5.0 and ctl.reachable(lx, ly, lz):
                d_s1 = math.dist(closed_xyz, (lx, ly, lz))
                lift_feed = min(LIFT_FEED, d_s1 / (dw_total / LIFT_MAX_W_DEG_S)) if dw_total > 1.0 else LIFT_FEED
                lift_accel = NORMAL_ACCEL if dw_total > 90.0 else LIFT_ACCEL
                s1_exit = min(LIFT_EXIT_VEL, lift_feed)
                moves.append((lx, ly, lz, throw_w, lift_feed, lift_accel, LIFT_JERK, min(FOLLOW_EXIT_VEL, lift_feed), s1_exit))
                s1_idx = 2
                drop = self.walls.throw_point((lx, ly, lz), self.cal.drop, side=chosen_side)
                s2_start_pos = (lx, ly, lz)
                s2_start_v = s1_exit
            else:
                s2_start_pos = closed_xyz
                s2_start_v = FOLLOW_EXIT_VEL
        else:
            s2_start_pos = closed_xyz
            s2_start_v = FOLLOW_EXIT_VEL

        est_s2 = throw_move_s(s2_start_pos, drop)
        open_delay = self.walls.open_delay(s2_start_pos, drop, est_s2)
        moves.append((*drop, throw_w, THROW_FEED, THROW_ACCEL, THROW_JERK, s2_start_v, STOP_VEL))
        s2_trigger_idx = s1_idx if s1_idx is not None else 1

        stamps = [now_dive]
        closing_holder = [None]

        def _on_seg(seg_idx):
            stamps.append(time.time())
            if seg_idx == 0:
                # Exact touchdown: fire pneumatic grab!
                th = threading.Thread(target=self.c.att.grab, daemon=True)
                th.start()
                closing_holder[0] = th
            if seg_idx == s2_trigger_idx:
                # Exact start of Stage 2 throw: fire timed valve release!
                self.opening = threading.Timer(open_delay, release_fast, args=(self.c.att,))
                self.opening.daemon = True
                self.opening.start()

        self._restore_accel = True
        self.reply, self.w = send_batch(self.c, moves, on_each=_on_seg)
        if closing_holder[0] is not None:
            closing_holder[0].join()

        descend_actual = stamps[1] - stamps[0] if len(stamps) > 1 else 0.0
        close_actual = stamps[2] - stamps[1] if len(stamps) > 2 else 0.0
        if s1_idx is not None:
            stage1_s = stamps[3] - stamps[2] if len(stamps) > 3 else 0.0
            stage2_s = stamps[4] - stamps[3] if len(stamps) > 4 else 0.0
        else:
            stage1_s = 0.0
            stage2_s = stamps[3] - stamps[2] if len(stamps) > 3 else 0.0
        drop_total = stage1_s + stage2_s
        side_note = " (same-side)" if throw_side_label == "same" else ""
        print(f"id {pick['id']}: PIPELINED pick+throw{side_note} | desc {descend_actual:.2f} + close {close_actual:.2f} + lift {stage1_s:.2f} + fling {stage2_s:.2f} = {descend_actual+close_actual+drop_total:.2f} s -> X{drop[0]:.0f} Y{drop[1]:.0f} W{throw_w:.0f}")
        _sort_record_post("event", {
            "type": "picked",
            "id": pick["id"], "y_mm": round(y_mm, 1),
            "angle_deg": pick.get("angle_deg"), "w_deg": round(w, 1),
            "heavy_side": pick.get("heavy_side"),
            "area_mm2": pick.get("area_mm2"), "length_mm": pick.get("length_mm"),
            "width_mm": pick.get("width_mm"), "conf": pick.get("conf"),
            "belt_speed_mm_s": round(speed, 1),
            "x_hover": round(x, 1), "x_down": round(x_down, 1), "x_closed": round(x_closed, 1),
            "start_late_s": round(start_late, 3),
            "descend_s": round(descend_actual, 3), "close_follow_s": round(close_actual, 3),
        })
        _sort_record_post("event", {
            "type": "dropped",
            "drop_xyz": [round(drop[0], 1), round(drop[1], 1), round(drop[2], 1)],
            "throw_w": throw_w, "heavy_side": pick.get("heavy_side"), "throw_side": throw_side_label,
            "took_s": round(drop_total, 3), "stage1_s": round(stage1_s, 3), "stage2_s": round(stage2_s, 3),
            "open_delay_s": round(open_delay, 3),
        })
        self._last_pick = pick
        self._done = done
        return True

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
        off_mid = abs(y_mm - min(self.cal.belt_width_mm, max(0.0, pick["y_mm"]))) > 0.5
        wide = pick.get("thin") is False
        shifted = f" (gripping at y {y_mm:.0f}, off the wall, fully open)" if off_mid else ""
        width = f", grip {pick['width_mm']:.0f} mm wide{' (fully open)' if wide else ''}" if "width_mm" in pick else ""
        if "conf" in pick:
            width += f", conf {pick['conf']:.2f} over {pick.get('detections', 0)} detections"
        print(f"id {pick['id']}: y {pick['y_mm']:.0f} mm{shifted}{width}, angle {angle} -> W{w:.0f}, "
              f"belt {speed:.0f} mm/s, pick line in {t_pick - time.time():.2f} s")

        # Prepare gripper while gliding to hover. When the piece is still far upstream, wait
        # briefly before leaving so the tracker refines y_mm/angle_deg/t_pick over more frames
        # and the robot glides smoothly straight into the pickup without a long dead pause.
        if getattr(self, "_gripper_closed_from_push", False):
            self._gripper_closed_from_push = False
            if isinstance(self.c.att, ctl.FingerGripper):
                self.opening = threading.Thread(target=self.c.att.release, daemon=True)
                self.opening.start()
        self.prepare_gripper(approach_close(pick, off_mid))
        if not self.walls.present:
            target_init = self.above(x, y_mm, self.hover_mm)
            est_init = self.route_time(self.c.pos or target_init, target_init, w, slow_turns=False)
            while t_at(x) - time.time() > est_init + APPROACH_LEAD_S + 0.06:
                time.sleep(0.025)
                t_pick, speed, updated = refresh_full(pick, t_pick, speed)
                if updated is not None:
                    pick.update(updated)
                    w_new = self.target_w(pick)
                    y_new = self.pick_y(pick, w_new)
                    if y_new is not None:
                        w, y_mm = w_new, y_new
                        sp_new = self.cal.reach(y_mm, self.radius)
                        if sp_new is not None:
                            _, x_out = sp_new
                            x = max(sp_new[0] + PICK_INSIDE_MM, min(x, x_out - speed * follow_s))
                    target_init = self.above(x, y_mm, self.hover_mm)
                    est_init = self.route_time(self.c.pos or target_init, target_init, w, slow_turns=False)

        late = False
        while True:
            if late:   # fallback only if badly late (> DIRECT_INTERCEPT_MAX_S)
                x = max(x, x_at(time.time() + CATCH_S))
            late = True
            if x + speed * follow_s > x_out:
                self.gripper_ready()
                print("  past the reach, skipped")
                return False
            target = self.above(x, y_mm, self.hover_mm)
            estimate = self.route_time(self.c.pos or target, target, w, slow_turns=False)
            t0 = time.time()
            if not self.walls.present:
                dist = math.dist(self.c.pos, target) if self.c.pos else 0.0
                dw = abs(w - self.w)
                spare_s = (t_at(x) - t0) - estimate
                if spare_s >= 0.22:
                    base_feed, app_accel, app_jerk = SMOOTH_APPROACH_FEED, SMOOTH_APPROACH_ACCEL, SMOOTH_APPROACH_JERK
                else:
                    base_feed, app_accel, app_jerk = APPROACH_FEED, APPROACH_ACCEL, APPROACH_JERK
                app_feed = min(base_feed, dist / (dw / APPROACH_MAX_W_DEG_S)) if (dw > 1.0 and dist > 1.0) else base_feed
                self._restore_accel = True
                self.goto_xyz(*target, w, app_feed, slow_turns=False,
                              accel=app_accel, jerk=app_jerk, start_v=STOP_VEL, end_v=STOP_VEL)
            else:
                self.goto_xyz(*target, w, ctl.FEED, slow_turns=False)
            print(f"  to hover over belt x {x:.0f}: estimated {estimate:.2f} s, took {time.time() - t0:.2f} s")
            t_pick, speed = refresh(pick, t_pick, speed)
            now_arr = time.time()
            if now_arr <= t_at(x):
                break
            late_by = now_arr - t_at(x)
            # If only slightly late (<= DIRECT_INTERCEPT_MAX_S), dive straight onto the object's live
            # position instead of stopping and making a clunky horizontal correction jump!
            if not self.walls.present and late_by <= DIRECT_INTERCEPT_MAX_S:
                x_live_closed = x_at(now_arr + follow_s)
                if x_live_closed <= x_out:
                    print(f"  direct intercept ({late_by:+.2f} s) without extra hover hop")
                    break
            print(f"  late by {late_by:.2f} s at belt x {x:.0f}, picking further along")
        self.gripper_ready()
        while time.time() < t_at(x):
            time.sleep(0.002)
            if t_at(x) - time.time() > 0.2:
                t_pick, speed = refresh(pick, t_pick, speed)

        # Down onto the live object position while moving with it, then follow smoothly while closing.
        now_dive = time.time()
        start_late = now_dive - t_at(x)
        x_down = x_at(now_dive + DESCEND_S) if (not self.walls.present and start_late > 0.0) else (x + speed * DESCEND_S)
        down = self.above(x_down, y_mm, GRIP_ABOVE_MM)
        t_desc0 = time.time()
        belt_f = speed * self.cal.scale
        is_large_or_wide = (pick.get("thin") is False) or (_pick_area(pick) >= 1800.0)
        close_extra = LARGE_CLOSE_EXTRA_S if is_large_or_wide else CLOSE_EXTRA_S
        x_closed = x_down + speed * (self.close_s + close_extra)
        closed_xyz = self.above(x_closed, y_mm, GRIP_ABOVE_MM)
        if not self.walls.present:
            # Pipeline [Descend, Close-Follow] in ONE USB write -> ZERO touchdown stop & ZERO USB gap!
            # Fire pneumatic grab() on exact Ok #0 (exact millisecond of touchdown, never early!).
            closing_holder = [None]
            stamps = [t_desc0]

            def _on_pick_seg(seg_idx):
                stamps.append(time.time())
                if seg_idx == 0:
                    th = threading.Thread(target=self.c.att.grab)
                    th.start()
                    closing_holder[0] = th

            self._restore_accel = True
            self.reply, self.w = send_batch(self.c, [
                (*down, w, DESCEND_FEED, DESCEND_ACCEL, DESCEND_JERK, STOP_VEL, min(belt_f, 450.0)),
                (*closed_xyz, w, belt_f, NORMAL_ACCEL, NORMAL_JERK, min(belt_f, 450.0), FOLLOW_EXIT_VEL),
            ], on_each=_on_pick_seg)
            if closing_holder[0] is not None:
                closing_holder[0].join()
            descend_actual = stamps[1] - stamps[0] if len(stamps) > 1 else 0.0
            close_actual = stamps[2] - stamps[1] if len(stamps) > 2 else 0.0
        else:
            self.goto_xyz(*down, w, DESCEND_FEED)
            descend_actual = time.time() - t_desc0
            if self.reply:
                print(f"  robot on the way down to X{down[0]:.0f} Y{down[1]:.0f} Z{down[2]:.1f}: {self.reply}")
            closing = threading.Thread(target=self.c.att.grab)
            closing.start()
            t_cl0 = time.time()
            self.goto(x_closed, y_mm, GRIP_ABOVE_MM, w, belt_f)
            closing.join()
            close_actual = time.time() - t_cl0
        print(f"  started {start_late:+.2f} s from arrival, descend {descend_actual:.3f} s, closed {close_actual:.3f} s following belt x {x_down:.0f} -> {x_closed:.0f}")
        _sort_record_post("event", {
            "type": "picked",
            "id": pick["id"], "y_mm": round(y_mm, 1),
            "angle_deg": pick.get("angle_deg"), "w_deg": round(w, 1),
            "heavy_side": pick.get("heavy_side"),
            "area_mm2": pick.get("area_mm2"), "length_mm": pick.get("length_mm"),
            "width_mm": pick.get("width_mm"), "conf": pick.get("conf"),
            "belt_speed_mm_s": round(speed, 1),
            "x_hover": round(x, 1), "x_down": round(x_down, 1), "x_closed": round(x_closed, 1),
            "start_late_s": round(start_late, 3),
            "descend_s": round(descend_actual, 3), "close_follow_s": round(close_actual, 3),
        })
        if not self.walls.present:
            return True   # drop throws straight across from here
        # Straight up to the robot's top and toward the drop spot, crossing the wall up there, still holding.
        lift = self.walls.lift_point(self.above(x_closed, y_mm, GRIP_ABOVE_MM), self.cal.drop[:2], w)
        self.goto_xyz(*lift, w, DROP_FEED)
        return True

    def drop(self, done=None, next_items=None, speed=None):
        """Drop/throw the held piece.
        With walls: one straight G01 to Walls.drop_point, opening DROP_EARLY_S early.
        Without walls: (1) choose opposite side (default) or same side (when a same-side next object
        would be missed or arrives within SAME_SIDE_HORIZON_S and runway >= SAME_SIDE_MIN_DY_MM),
        (2) vertical pull-out by LIFT_CLEAR_MM (or max_stone_mm + 15 mm from depth) while
        pre-rotating W to throw_w (+-90, bulky/heavy end pointed outward toward the chosen throw
        edge), then (3) high-speed whip (Y = +-280, X in [-100, -30], Z = -790) with W already
        aligned, opening THROW_EARLY_S early."""
        t0 = time.time()
        stage1_s = 0.0
        throw_w = None
        throw_side_label = None
        last_pick = getattr(self, "_last_pick", None)
        if not self.walls.present:
            start_y = self.c.pos[1] if self.c.pos is not None else 0.0
            opp_side = -1.0 if start_y >= 0.0 else 1.0
            chosen_side = self._choose_throw_side(
                self.c.pos, pick_w=self.w, pick=last_pick,
                done=done if done is not None else getattr(self, "_done", None),
                next_items=next_items, speed=speed,
            )
            throw_side_label = "same" if (chosen_side * opp_side < 0.0) else "opposite"
            drop = self.walls.throw_point(self.c.pos, self.cal.drop, side=chosen_side)
            if ROTATE:
                throw_w = self.walls.throw_w_for(self.w, start_y, drop[1], last_pick)
            # Direct 1-arc lift-and-throw when depth confirms clear belt (< DIRECT_THROW_MAX_STONE_MM),
            # jaws are ALREADY aligned out of the throw path (|dW| <= DIRECT_THROW_MAX_DW_DEG), and
            # full runway (>= 100 mm) is available -> saves ~140 ms and eliminates a mid-air waypoint!
            s2_start_v = STOP_VEL
            max_st = float((last_pick or {}).get("max_stone_mm") or 0.0)
            dw_total = abs(throw_w - self.w) if throw_w is not None else 0.0
            direct_arc = (
                self.c.pos is not None
                and last_pick is not None
                and "max_stone_mm" in last_pick
                and max_st < DIRECT_THROW_MAX_STONE_MM
                and dw_total <= DIRECT_THROW_MAX_DW_DEG
                and abs(drop[1] - self.c.pos[1]) >= 100.0
            )
            s1_move = None
            if direct_arc:
                s2_start_v = FOLLOW_EXIT_VEL
            elif self.c.pos is not None and LIFT_CLEAR_MM > 0:
                lift_mm = min(LIFT_MAX_MM, max(LIFT_CLEAR_MM, max_st + 15.0))
                lx, ly, lz = self.c.pos[0], self.c.pos[1], min(CROSS_Z, self.c.pos[2] + lift_mm)
                if last_pick is not None and "max_stone_mm" in last_pick and max_st < 15.0:
                    dy_rem = drop[1] - ly
                    if abs(dy_rem) > 90.0:
                        cand_x = lx + 0.25 * (drop[0] - lx)
                        cand_y = ly + math.copysign(min(30.0, 0.15 * abs(dy_rem)), dy_rem)
                        if ctl.reachable(cand_x, cand_y, lz):
                            lx, ly = cand_x, cand_y
                if lz > self.c.pos[2] + 5.0 and ctl.reachable(lx, ly, lz):
                    dw = abs(throw_w - self.w) if throw_w is not None else 0.0
                    d_s1 = math.dist(self.c.pos, (lx, ly, lz))
                    lift_feed = min(LIFT_FEED, d_s1 / (dw / LIFT_MAX_W_DEG_S)) if dw > 1.0 else LIFT_FEED
                    lift_accel = NORMAL_ACCEL if dw > 90.0 else LIFT_ACCEL
                    s1_exit = min(LIFT_EXIT_VEL, lift_feed)
                    s1_move = (lx, ly, lz, throw_w if throw_w is not None else self.w,
                               lift_feed, lift_accel, LIFT_JERK, min(FOLLOW_EXIT_VEL, lift_feed), s1_exit)
                    s2_start_v = s1_exit
                    drop = self.walls.throw_point((lx, ly, lz), self.cal.drop, side=chosen_side)
        else:
            drop = self.walls.drop_point(self.cal.drop[:2])
            s2_start_v = None
            s1_move = None
        x, y = drop[0], drop[1]
        if not self.walls.present and s1_move is not None:
            # Pipeline [Stage 1 Lift, Stage 2 Throw] in ONE USB write -> ZERO mid-air pause!
            # Start the valve-open timer right when Ok #0 arrives (exact start of Stage 2!).
            start = (s1_move[0], s1_move[1], s1_move[2])
            est_s = throw_move_s(start, drop)
            delay = self.walls.open_delay(start, drop, est_s)
            tw_final = throw_w if throw_w is not None else self.w
            s2_move = (*drop, tw_final, THROW_FEED, THROW_ACCEL, THROW_JERK, s2_start_v, STOP_VEL)
            stamps = [time.time()]

            def _on_drop_seg(seg_idx):
                stamps.append(time.time())
                if seg_idx == 0:
                    self.opening = threading.Timer(delay, release_fast, args=(self.c.att,))
                    self.opening.daemon = True
                    self.opening.start()

            self._restore_accel = True
            self.reply, self.w = send_batch(self.c, [s1_move, s2_move], on_each=_on_drop_seg)
            stage1_s = stamps[1] - stamps[0] if len(stamps) > 1 else 0.0
            stage2_s = stamps[2] - stamps[1] if len(stamps) > 2 else 0.0
        else:
            high = self.c.pos and (not self.walls.present or self.c.pos[2] >= self.walls.over_z - 1e-6)
            start = self.c.pos if high else None
            est_s = throw_move_s(start, drop) if (start and not self.walls.present) else (
                self.move_time(start, drop) if start else 0.0
            )
            delay = start and self.walls.open_delay(start, drop, est_s)
            if start:
                self.opening = threading.Timer(delay, release_fast, args=(self.c.att,))
                self.opening.daemon = True
                self.opening.start()
            feed = DROP_FEED if self.walls.present else THROW_FEED
            accel = None if self.walls.present else THROW_ACCEL
            jerk = None if self.walls.present else THROW_JERK
            end_v = None if self.walls.present else STOP_VEL
            if accel is not None:
                self._restore_accel = True
            t_s2 = time.time()
            self.goto_xyz(*drop, w=throw_w, feed=feed, slow_turns=self.walls.present,
                          accel=accel, jerk=jerk, start_v=s2_start_v, end_v=end_v)
            stage2_s = time.time() - t_s2
        for line in self.reply:
            print(f"  robot: {line}")
        if not start:
            release_fast(self.c.att)
        how = f"opening {delay:.2f} s after the start" if start else "opened there"
        took_drop = time.time() - t0
        heavy_side = (last_pick or {}).get("heavy_side")
        side_note = " (same-side for next)" if throw_side_label == "same" else ""
        print(f"  to drop-off X{x:.0f} Y{y:.0f} Z{drop[2]:.0f} W{throw_w if throw_w is not None else self.w:.0f}{side_note}"
              f" took {took_drop:.2f} s (lift {stage1_s:.2f} + fling {stage2_s:.2f}), {how}")
        _sort_record_post("event", {
            "type": "dropped",
            "drop_xyz": [round(x, 1), round(y, 1), round(drop[2], 1)],
            "throw_w": throw_w, "heavy_side": heavy_side, "throw_side": throw_side_label,
            "took_s": round(took_drop, 3), "stage1_s": round(stage1_s, 3), "stage2_s": round(stage2_s, 3),
            "open_delay_s": round(delay, 3) if start else None,
        })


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


def _sort_record_post(endpoint: str, payload: dict | None = None, block: bool = False) -> None:
    """Notify live.py /sort_record/<endpoint> without ever blocking or breaking picking."""
    base = PICK_URL.rsplit("/", 1)[0]
    url = f"{base}/sort_record/{endpoint}"
    raw = json.dumps(payload or {}).encode("utf-8")

    def _send():
        try:
            req = urllib.request.Request(url, data=raw, headers={"Content-Type": "application/json"}, method="POST")
            urllib.request.urlopen(req, timeout=1.0 if block else 0.35).read()
        except Exception:
            pass

    if block:
        _send()
    else:
        threading.Thread(target=_send, daemon=True).start()


BIG_PROTECT_MARGIN_S = 0.25   # extra safety margin when checking if picking a smaller item risks a bigger one
BIG_EDGE_MARGIN_S = 0.35      # extra margin when the bigger item is near a belt edge (narrow reach window)
BIG_RATIO = 1.30              # treat an item >= 1.30x larger as significantly bigger (worth sacrificing an earlier small one)
BIG_PENDING_HORIZON_S = 2.0   # hold off briefly on a smaller item if a much bigger pending item is arriving within this window
BIG_PENDING_MAX_WAIT_S = 0.25 # never hold off longer than this waiting for a pending big item's grip


def _pick_size(pick: dict) -> tuple[float, float]:
    """Size score for prioritization: larger area_mm2 first, then length_mm."""
    return (float(pick.get("area_mm2") or 0.0), float(pick.get("length_mm") or 0.0))


def _pick_area(pick: dict) -> float:
    area = pick.get("area_mm2")
    if area is not None and float(area) > 0:
        return float(area)
    length = pick.get("length_mm")
    return float(length) * 20.0 if length is not None else 0.0


def _pick_value(pick: dict) -> float:
    """Super-linear priority value (area**1.35) so one large item outweighs several small ones."""
    return max(1.0, _pick_area(pick)) ** 1.35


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
    ol, ow = pick.get("obj_length_mm"), pick.get("obj_width_mm")
    too_small = (
        pick.get("grip_status") == "too_small"
        or (ol is not None and ow is not None and max(ol, ow) < MIN_OBJ_LENGTH_MM and min(ol, ow) < MIN_OBJ_WIDTH_MM)
    )
    if too_small:
        if pick["id"] not in done:
            print(f"id {pick['id']}: too small (< {MIN_OBJ_LENGTH_MM:.0f}x{MIN_OBJ_WIDTH_MM:.0f} mm), skipped")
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


def refresh_full(pick, t_pick, speed):
    """Latest (t_pick, speed, updated_fields) for this object while waiting upstream to start gliding."""
    data = fetch()
    for p in (data or {}).get("picks", []):
        if p["id"] == pick["id"] and data.get("speed_mm_s"):
            upd = {k: p[k] for k in ("t_pick", "y_mm", "center_t_pick", "center_y_mm", "angle_deg", "heavy_side", "max_stone_mm", "width_mm", "thin") if k in p}
            return p["t_pick"], data["speed_mm_s"], upd
    return t_pick, speed, None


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
    ap = argparse.ArgumentParser()
    ap.add_argument("--push-edges", action="store_true", help="push items close to either belt edge at +10 mm above belt")
    ap.add_argument("--push-above", type=float, default=PUSH_ABOVE_MM, help="mm above belt surface when pushing (default 10 mm)")
    args, _ = ap.parse_known_args()
    signal.signal(signal.SIGINT, signal.default_int_handler)   # Ctrl-C / STOP button also when started with SIGINT ignored (&)
    status = fetch()
    if status is None:
        print(f"! tracker not answering at {PICK_URL} - start live.py first")
    cal = load_cal(status)
    if cal.drop is None:
        raise SystemExit(f"! {rc.CAL_FILE.name} has no drop spot: run python3 robot_calibration.py")
    c, shutdown = connect()
    p = Picker(c, cal, push_edges=args.push_edges, push_above_mm=args.push_above)
    if args.push_edges:
        print(f"PUSH TEST MODE: pushing near-edge items (|Y| >= {PUSH_EDGE_ROBOT_Y_MM:.0f} mm) at +{p.push_above_mm:.0f} mm above belt; picking middle normally")
    try:
        p.setup()
        speed = ctl.choose_conveyor_speed()
        c.conv.set(speed)
        _sort_record_post("start", {"source": "belt_pick", "belt_pct": getattr(p, "belt_pct", None)}, block=True)
        p.run()
    except KeyboardInterrupt:
        pass
    except RuntimeError as e:
        print(f"! stopped: {e}")
    finally:
        _sort_record_post("stop", {}, block=True)
        shutdown()


if __name__ == "__main__":
    main()
