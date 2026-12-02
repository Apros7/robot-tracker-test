"""
Delta X S controller with exchangeable attachments + conveyor belt.

pip install pyserial
Close Delta X Software first (only one program can hold the robot's COM port).
Run from the VS Code terminal:  python delta_control.py

At startup you choose the attachment (suction cup, servo gripper, pneumatic gripper, ...)
and the conveyor speed. Once connected the robot always does G28 (W's frame is only known after
it), then goes home; with a gripper (2, 3 or 5) it turns W to W_ZERO, perpendicular to the belt. The conveyor runs from the Uno
(firmware/belt_valve: BTS7960 on D11), so the Uno must be plugged in for the conveyor. The pneumatic gripper's valve is on
the Jetson's header pin 29 (valve_gpio.py), not on the Uno.

Commands (same for every attachment):
  start          home robot + short attachment test, W to W_ZERO (cable-neutral)
  X Y Z          move there (lift to safe height, move, lower; same X Y = straight up/down). Refused before sending when it is
                 outside WORKSPACE; crosses lower than SAFE_Z when SAFE_Z is out of reach there
  X Y Z g        move there, grab, lift
  X Y Z r        move there, release, lift
  jog            arrow keys move the robot JOG_STEP_MM in XY at the current Z and print
                 the position: left/right = -X/+X, up/down = +Y/-Y. Enter or q leaves.
  g / r          grab / release at current position
  home           go to home position (no W rotation)
  off            attachment off (vacuum off / gripper open)
  belt N         conveyor speed N % (0..100), belt 0 = stop
  a TEXT         send TEXT raw to the attachment Arduino (e.g.  a +  or  a 5)
  G... / M...    raw G-code straight to the robot (W refused beyond W_ZERO +- W_RANGE)
  run FILE       run a sequence file line by line (e.g. run pick_place.txt)
  q              quit (attachment off, conveyor stop)
  # ...          comment, ignored

After 30 s without commands: attachment off, robot goes home (conveyor keeps running).
"""
import math
import os
import re
import sys
import threading
import time

import serial
import serial.tools.list_ports

import valve_gpio

# ---------------- settings ----------------
BAUD = 115200
ROBOT_PORT = None      # e.g. "COM5" - set to skip auto-detection of the robot
HOME_POS = (2.5, 5.5, -730.0)
SAFE_Z = -740.0        # travel height
Z_MIN = -950.0         # lowest allowed Z for "X Y Z" moves - set from your table!
XY_MAX = 300.0         # max distance from center in XY for "X Y Z" moves (the widest WORKSPACE radius)
# Reachable XY radius by height, (Z, radius) from low to high, linear in between: the circle that is
# reachable in every direction. A delta's working space narrows towards the top: on 2026-10-24 the
# firmware refused X270 Y110 at SAFE_Z ("desired point is outside moving area") although jogging there
# at Z -835 worked, and jogs reached radius 292 at Z -835..-845. -760 and up measured 2026-11-17 (8
# directions, 2 mm steps, see TOP_*): the smallest radius reached per height, less 2 mm. -760..-790 is
# still a PLACEHOLDER (not measured).
WORKSPACE = ((Z_MIN, XY_MAX), (-790.0, XY_MAX), (-760.0, 200.0), (-750.0, 188.0), (-740.0, 148.0), (HOME_POS[2], 116.0))
# Above TOP_FROM_Z the reach is a rounded triangle, not a circle (measured 2026-11-17 at Z -730: 152 mm
# at 0 and 180 deg, 124 at 45 and 135, 118 at 270, >= 200 at 90, 225 and 315; -740: 160 at 45/135, 150 at
# 270, >= 200 elsewhere; -750: 190 at 270, >= 200 elsewhere; -760: >= 200 everywhere). Modelled as a
# triangle whose sides are WORKSPACE's radius from X0 Y0, facing TOP_SIDES_DEG (from +X toward +Y),
# cut off at TOP_CAP (200, the farthest tried). Inside every measured point, so conservative.
TOP_FROM_Z = -760.0
TOP_SIDES_DEG = (30.0, 150.0, 270.0)
TOP_CAP = 200.0
# Gripper rotation. Our programs' W 0 is robot W = W_ZERO, where the cables hang untwisted, and W
# may only turn W_RANGE either way from there or the cables break. Found by the operator on 2026-11-14
# after a G28, with the pneumatic gripper (attachment 5): robot W -70, perpendicular to the belt.
# The servo gripper's was -40 (2026-10-24). Recheck after a gripper change or if the homing changes.
W_ZERO = -70.0
W_RANGE = 90.0
REFUSED = ("outside", "unknown")   # robot replies (lowercase) that mean the command was not done
FEED = 900             # belt_pick.py / belt_follow.py chase the belt at this speed
MANUAL_FEED = 200      # speed for this file's own command line (precise calibration)
JOG_STEP_MM = 10.0     # one arrow key press in "jog"
IDLE_TIMEOUT = 45.0    # s
GRIPPER_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "gripper")
SERVO_ADAPTER = (0x1A86, 0x55D3)   # CH343 of the servo gripper's Bus Servo Adapter
# ------------------------------------------


def max_radius(z):
    """Largest reachable XY distance from X0 Y0 at height z (robot units), from WORKSPACE.
    0 outside Z_MIN..home height."""
    if z < WORKSPACE[0][0] or z > WORKSPACE[-1][0]:
        return 0.0
    for (z0, r0), (z1, r1) in zip(WORKSPACE, WORKSPACE[1:]):
        if z <= z1:
            return r0 + (r1 - r0) * (z - z0) / (z1 - z0) if z1 > z0 else r1
    return WORKSPACE[-1][1]


def reach_at(x, y, z):
    """Largest reachable XY distance from X0 Y0 at height z in the direction of (x, y): max_radius(z),
    and above TOP_FROM_Z out to the triangle (TOP_SIDES_DEG) up to TOP_CAP."""
    r = max_radius(z)
    if z <= TOP_FROM_Z or r == 0.0 or (x == 0 and y == 0):
        return r
    deg = math.degrees(math.atan2(y, x))
    off = min(abs((deg - side + 180.0) % 360.0 - 180.0) for side in TOP_SIDES_DEG)   # <= 60
    return max(r, min(TOP_CAP, r / math.cos(math.radians(off))))


def reachable(x, y, z):
    return WORKSPACE[0][0] <= z <= WORKSPACE[-1][0] and math.hypot(x, y) <= reach_at(x, y, z) + 1e-6


def travel_height(start, end, top=SAFE_Z):
    """Z to cross from start to end (robot X, Y, Z): `top`, or as high as WORKSPACE allows
    above both ends, never below either end's Z. When even that is out of reach straight above
    start, callers go diagonally from start instead of lifting first. Same X Y at both ends: no
    lift, straight up or down."""
    low = max(start[2], end[2])
    if abs(start[0] - end[0]) < 0.05 and abs(start[1] - end[1]) < 0.05:
        return low
    z = max(top, low)
    while z > low and not (reachable(start[0], start[1], z) and reachable(end[0], end[1], z)):
        z = max(low, z - 1.0)
    return z


def robot_w(w):
    """Robot W (degrees) for program W `w` (0 = cable-neutral). ValueError beyond W_RANGE."""
    if abs(w) > W_RANGE + 1e-6:
        raise ValueError(f"W {w:.1f} is more than {W_RANGE:.0f} deg from neutral: the cables would break")
    return W_ZERO + w


def raw_w_ok(line):
    """False when raw G-code turns W further than W_RANGE from W_ZERO (robot W in the line)."""
    m = re.search(r"W\s*(-?[\d.]+)", line.upper())
    return m is None or abs(float(m.group(1)) - W_ZERO) <= W_RANGE + 1e-6


def read_for(s, seconds):
    end = time.time() + seconds
    out = ""
    while time.time() < end:
        out += s.read(s.in_waiting or 1).decode(errors="ignore")
    return out


def open_port(device):
    return serial.Serial(device, BAUD, timeout=0.5, write_timeout=1)


# =================== attachments ===================
# To add a new attachment: copy a class, change it, add it to ATTACHMENTS.

class Attachment:
    name = "base"
    port = None        # fixed COM port, or None for auto-detect
    z_offset = 0.0     # mm added to Z of "X Y Z" moves (tool length difference)
    signature = None   # text the Arduino answers to "?" (None = no Arduino)

    def __init__(self):
        self.ser = None
        self.lock = threading.Lock()

    def matches(self, reply):
        return self.signature is not None and self.signature in reply

    def open(self): pass           # find_devices calls it first (hardware that isn't a serial port)
    def close(self): pass          # after off() at the end; the serial port is closed by the caller
    def startup_test(self): pass
    def prepare_grab(self): pass   # called before moving to a grab position
    def grab(self): print("  (no attachment)")
    def release(self): print("  (no attachment)")
    def off(self): pass
    def heartbeat(self): pass
    def raw(self, text):
        if not self.ser:
            print("  (no attachment Arduino)")
            return
        with self.lock:
            self.ser.write(text.encode())
            print(read_for(self.ser, 0.5).rstrip())

    @property
    def is_active(self):
        return False   # True = needs switching off at idle


class NoAttachment(Attachment):
    name = "No attachment (robot only)"


class SuctionCup(Attachment):
    name = "Suction cup (vacuum pump + valve)"
    port = None        # e.g. "COM7"
    z_offset = 0.0
    signature = "VAC"
    PUMP_SPINUP = 0.5
    GRAB_DWELL = 0.4
    RELEASE_DWELL = 0.3
    HEARTBEAT = 5.0

    def __init__(self):
        super().__init__()
        self.pump_on = self.valve_on = False
        self.last_hb = 0

    def cmd(self, c):
        with self.lock:
            self.ser.reset_input_buffer()
            self.ser.write(c.encode())
            reply = self.ser.readline().decode(errors="ignore").strip()
            if reply != "OK":
                print(f"  ! vacuum replied '{reply}'")

    def set_pump(self, on):
        self.cmd("P" if on else "p"); self.pump_on = on

    def set_valve(self, on):
        self.cmd("V" if on else "v"); self.valve_on = on

    def startup_test(self):
        print("  pump on, valve click")
        self.set_pump(True)
        self.set_valve(True); time.sleep(0.5)
        self.set_valve(False); time.sleep(0.3)

    def prepare_grab(self):
        if not self.pump_on:
            print("  pump on")
            self.set_pump(True)
            time.sleep(self.PUMP_SPINUP)

    def grab(self):
        self.prepare_grab()
        self.set_valve(True)
        time.sleep(self.GRAB_DWELL)

    def release(self):
        self.set_valve(False)
        time.sleep(self.RELEASE_DWELL)

    def off(self):
        self.set_valve(False)
        self.set_pump(False)

    def heartbeat(self):
        if time.time() - self.last_hb > self.HEARTBEAT:
            with self.lock:
                self.ser.write(b"h")
            self.last_hb = time.time()

    @property
    def is_active(self):
        return self.pump_on or self.valve_on


class FingerGripper(Attachment):
    """A gripper with fingers that can also close part way (belt_pick uses that)."""
    def close_to(self, fraction): pass   # 0 = open, 1 = closed; waits until there


class StepperGripper(FingerGripper):
    name = "Stepper gripper (worm drive, CNC shield)"
    port = None        # e.g. "COM8"
    z_offset = 0.0     # set if the gripper tips sit higher/lower than the suction cup
    signature = "stroke="
    MOVE_TIMEOUT = 10.0
    STATUS_RE = re.compile(r"pos=(-?\d+)\s+stroke=(-?\d+)")

    def __init__(self):
        super().__init__()
        self.closed = False

    def status(self):
        """Return (pos, stroke) from the Arduino."""
        with self.lock:
            self.ser.reset_input_buffer()
            self.ser.write(b"?")
            end = time.time() + 1.0
            while time.time() < end:
                line = self.ser.readline().decode(errors="ignore")
                m = self.STATUS_RE.search(line)
                if m:
                    return int(m.group(1)), int(m.group(2))
        return None, None

    def go(self, ch, fraction):
        """Send o / c / 1-9 and wait until the gripper has arrived."""
        _, stroke = self.status()
        if stroke is None:
            print("  ! gripper not answering")
            return
        target = int(stroke * fraction)
        with self.lock:
            self.ser.write(ch.encode())
        end = time.time() + self.MOVE_TIMEOUT
        while time.time() < end:
            time.sleep(0.15)
            pos, _ = self.status()
            if pos == target:
                return
        print(f"  ! gripper did not reach {target}")

    def close_to(self, fraction):
        tenth = round(fraction * 10)          # the Arduino knows o, c and 1-9 (10..90 %)
        self.go("o" if tenth <= 0 else "c" if tenth >= 10 else str(tenth), tenth / 10)

    def startup_test(self):
        print("  gripper test: half close, open")
        self.go("5", 0.5)
        self.go("o", 0.0)
        self.closed = False

    def prepare_grab(self):
        if self.closed:
            self.release()

    def grab(self):
        self.go("c", 1.0)
        self.closed = True

    def release(self):
        self.go("o", 0.0)
        self.closed = False

    def off(self):
        self.release()   # open = safe state, and the next power-up assumes open

    @property
    def is_active(self):
        return self.closed


class ServoGripper(FingerGripper):
    name = "Servo gripper v2 (2x ST3215, Bus Servo Adapter)"
    z_offset = 0.0     # set if the fingertips sit higher/lower than the suction cup
    MOVE_TIMEOUT = 1.5
    ARRIVED = 15       # counts from the goal that count as arrived

    def __init__(self):
        super().__init__()
        sys.path.insert(0, GRIPPER_DIR)
        from gripper_v2_control import OPEN_DEG, Gripper
        # No port given: auto-detection only matches the CH343 adapter (1a86:55d3).
        # The robot (a Teensy) and the conveyor's Arduino are on /dev/ttyACM* / ttyUSB* - never pass those.
        try:
            self.g = Gripper()
        except (RuntimeError, OSError) as e:
            raise SystemExit(f"{self.name}: {e}")
        self.ser = self.g.bus.ser   # closed on quit like the Arduino ports
        self.open_deg = min(OPEN_DEG, self.g.cal["max_deg"])
        self.closed = False

    def move(self, deg):
        """Both fingers to this opening (degrees, 0 = closed); waits until they get there."""
        deg = max(0.0, min(deg, self.g.cal["max_deg"]))
        with self.lock:
            self.g.set_opening(deg)
            goals = {i: self.g.pos_for(i, deg) for i in self.g.ids}
            end = time.time() + self.MOVE_TIMEOUT
            while time.time() < end:
                time.sleep(0.05)
                states = {i: self.g.state(i) for i in self.g.ids}
                if all(s and abs(s[0] - goals[i]) <= self.ARRIVED for i, s in states.items()):
                    return
        print(f"  ! gripper did not reach {deg:.1f} deg")

    def close_to(self, fraction):
        self.move(self.open_deg * (1 - fraction))

    def startup_test(self):
        print("  gripper test: half close, open")
        self.close_to(0.5)
        self.release()

    def prepare_grab(self):
        if self.closed:
            self.release()

    def grab(self):
        """Close until both fingers touch something. False = nothing held."""
        with self.lock:
            held = self.g.grip()
        self.closed = True
        return held

    def release(self):
        self.move(self.open_deg)
        self.closed = False

    def off(self):
        self.release()

    def raw(self, text):
        print("  (servo gripper has no Arduino - use g / r / off)")

    @property
    def is_active(self):
        return self.closed


class PneumaticGripper(FingerGripper):
    """Air-driven fingers on a valve switched by the Jetson's header pin 29 (valve_gpio.Valve: pin high =
    valve on). Only fully open or fully closed: close_to rounds, so belt_pick's pre-close (0.3) and
    jog close (0.9) leave it open / close it. open() (from find_devices) takes the GPIO line with the
    valve off; close() switches it off and lets the line go, so the next program can take it."""
    name = "Pneumatic gripper (valve on the Jetson's pin 29)"
    z_offset = 0.0
    signature = None   # no Arduino
    CLOSE_ON = True    # valve on closes the fingers; False if the air lines are the other way round
    CLOSE_S = 0.1      # s from the command to the fingers closed (operator 2026-11-16: pneumatics are near
    OPEN_S = 0.1       #   immediate, assume 0.1 s each way; 0.08 before, see AGENTS.md)

    def __init__(self):
        super().__init__()
        self.closed = False
        self.valve = None

    def open(self):
        if self.valve is None:
            self.valve = valve_gpio.Valve()

    def close(self):
        if self.valve is not None:
            self.valve.close()
            self.valve = None
        self.closed = False

    def set_valve(self, on):
        """Switch the valve (takes the GPIO line first if open() wasn't called). Takes microseconds."""
        self.open()
        with self.lock:
            self.valve.set(on)

    def close_to(self, fraction):
        if fraction >= 0.5:
            self.grab()
        else:
            self.release()

    def startup_test(self):
        # no close/open test (operator 2026-11-17: the start looked twitchy to customers); just open
        self.release()

    def prepare_grab(self):
        if self.closed:
            self.release()

    def grab(self):
        """Close and wait CLOSE_S. Can't tell whether anything is held (returns None)."""
        self.set_valve(self.CLOSE_ON)
        self.closed = True
        time.sleep(self.CLOSE_S)

    def release(self):
        self.set_valve(not self.CLOSE_ON)
        self.closed = False
        time.sleep(self.OPEN_S)

    def off(self):
        self.release()

    @property
    def is_active(self):
        return self.closed


# Appended at the end so the numbers typed at start (1-4) keep meaning what they did.
ATTACHMENTS = [SuctionCup, StepperGripper, ServoGripper, NoAttachment, PneumaticGripper]


# =================== conveyor ===================
# Lives on the Uno (firmware/belt_valve, BTS7960 RPWM on D11), alone since the valve moved to the Jetson. With the old
# stepper firmware it shared the gripper's serial port + lock; the stepper gripper (StepperGripper) is retired.

class Conveyor:
    port = None          # e.g. "COM8" - only needed if the gripper is NOT the attachment
    signature = "belt="

    def __init__(self):
        self.ser = None
        self.lock = threading.Lock()
        self.speed = 0

    def attach(self, ser, lock):
        self.ser, self.lock = ser, lock

    def set(self, pct):
        if not self.ser:
            print("  (no conveyor Arduino)")
            return
        pct = max(0, min(100, int(pct)))
        with self.lock:
            self.ser.write(f"b{pct}\n".encode())
        self.speed = pct
        print(f"  conveyor {pct} %")


def choose_attachment():
    print("Which attachment is mounted?")
    for i, cls in enumerate(ATTACHMENTS, 1):
        print(f"  {i}  {cls.name}")
    while True:
        a = input("Number: ").strip()
        if a.isdigit() and 1 <= int(a) <= len(ATTACHMENTS):
            att = ATTACHMENTS[int(a) - 1]()
            print(f"-> {att.name}\n")
            return att
        print("  ? type one of the numbers above")


def choose_conveyor_speed():
    while True:
        a = input("Conveyor speed 0-100 % (Enter = off): ").strip()
        if a == "":
            return 0
        if a.isdigit() and 0 <= int(a) <= 100:
            print(f"-> conveyor {a} %\n")
            return int(a)
        print("  ? type a number 0-100")


# =================== port detection ===================

def find_devices(att, conv):
    """Open the attachment, then find the robot, the attachment's Arduino and the conveyor.
    Returns the robot's serial port. On failure (robot not found, port error) everything this
    opened is let go again (`att.close()`, ports closed) before the exception goes on, so a caller
    that stays alive (the touchscreen menu) can retry: before, the valve's GPIO line stayed held
    and every later Home failed with "line 105 is held by another program"."""
    try:
        return _find_devices(att, conv)
    except BaseException:
        for s in {att.ser, conv.ser} - {None}:
            try:
                s.close()
            except Exception:
                pass
        att.ser = conv.ser = None
        try:
            att.close()
        except Exception:
            pass
        raise


def _find_devices(att, conv):
    att.open()
    robot = open_port(ROBOT_PORT) if ROBOT_PORT else None
    if att.port:
        att.ser = open_port(att.port)
    if isinstance(att, StepperGripper) and att.ser:
        conv.attach(att.ser, att.lock)          # same Arduino
    elif conv.port:
        conv.attach(open_port(conv.port), threading.Lock())
    if robot and (att.ser or att.signature is None) and conv.ser:
        time.sleep(2)  # Arduino resets when the port opens
        return robot

    known = [cls.signature for cls in ATTACHMENTS if cls.signature]
    ports = serial.tools.list_ports.comports()
    print("Ports found:")
    for p in ports:
        print(f"  {p.device} - {p.description}")
    for p in ports:
        if "bluetooth" in p.description.lower():
            continue  # Bluetooth COM ports can hang forever
        if p.device in (ROBOT_PORT, att.port, conv.port):
            continue
        if (p.vid, p.pid) == SERVO_ADAPTER:
            continue  # servo bus at 1 Mbaud - never probe it with "?" / "IsDelta"
        need_robot = robot is None
        need_att = att.signature is not None and att.ser is None
        need_conv = conv.ser is None
        if not (need_robot or need_att or need_conv):
            break
        print(f"Checking {p.device} ...", flush=True)
        try:
            s = open_port(p.device)
            time.sleep(2)  # Arduino resets when the port opens
            s.reset_input_buffer()
            # Ask "?" first: our Arduinos answer it. Never send "IsDelta" to them
            # (the 's' in it would make the gripper save a new stroke).
            s.write(b"?\n")
            reply = read_for(s, 1.0)
            if need_att and att.matches(reply):
                att.ser = s
                print(f"  -> {att.name}")
                if need_conv and conv.signature in reply:
                    conv.attach(s, att.lock)
                    print("  -> conveyor (same Arduino)")
                continue
            if need_conv and conv.signature in reply:
                conv.attach(s, threading.Lock())
                print("  -> conveyor")
                continue
            if any(sig in reply for sig in known):
                print("  -> other attachment, not used")
                s.close()
                continue
            if need_robot:
                s.reset_input_buffer()
                s.write(b"IsDelta\n")
                if "YesDelta" in read_for(s, 1.0):
                    robot = s
                    print("  -> robot")
                    continue
            s.close()
        except (serial.SerialException, OSError) as e:
            print(f"  skipped ({e})")

    if robot is None:
        raise SystemExit("Robot not found. Plugged in? Delta X Software closed?")
    if att.signature is not None and att.ser is None:
        raise SystemExit(f"{att.name}: Arduino not found. Plugged in? Serial Monitor closed?")
    if conv.ser is None:
        print("  ! conveyor Arduino not found - running without conveyor")
    return robot


# =================== robot + controller ===================

def serial_alive(ser) -> bool:
    """True when `ser` is still backed by a live OS device (catches USB disconnect / deleted ttyACM)."""
    if not isinstance(ser, serial.Serial):
        return True
    if not getattr(ser, "is_open", True):
        return False
    try:
        fd = ser.fileno()
        if isinstance(fd, int) and fd >= 0 and os.fstat(fd).st_nlink == 0:
            return False
    except (OSError, ValueError):
        return False
    port = getattr(ser, "port", None)
    if isinstance(port, str) and port.startswith("/dev/") and not os.path.exists(port):
        return False
    return True


class Controller:
    def __init__(self, robot_ser, att, conv, feed=FEED):
        self.robot = robot_ser
        self.feed = feed     # F of home / move_to / lift; main() passes MANUAL_FEED
        self.att = att
        self.conv = conv
        self.robot_lock = threading.Lock()
        self.action_lock = threading.Lock()
        self.pos = None
        self.at_home = False
        self.last_activity = time.time()
        self.running = True

    def robot_cmd(self, cmd, timeout=30, done=()):
        """Send cmd and wait for its Ok. Returns (ok, other reply lines). A reply line starting with
        one of `done` (lowercase) also counts as Ok."""
        with self.robot_lock:
            if not serial_alive(self.robot):
                raise OSError("robot USB serial port disconnected")
            self.robot.reset_input_buffer()
            self.robot.write((cmd + "\n").encode())
            lines = []
            end = time.time() + timeout
            while time.time() < end:
                line = self.robot.readline().decode(errors="ignore").strip()
                if not line:
                    if not serial_alive(self.robot):
                        raise OSError("robot USB serial port disconnected")
                    continue
                if line.lower().startswith(("ok",) + tuple(done)):
                    return True, lines + ([line] if not line.lower().startswith("ok") else [])
                if any(word in line.lower() for word in REFUSED):
                    print(f"  robot: {line}")
                    return False, lines + [line]
                lines.append(line)
            print(f"  ! no Ok for '{cmd}'")
            return False, lines

    def robot_cmds(self, cmds, timeout=30, on_each=None):
        """Pipeline multiple G01 commands into Delta X S's motion queue in one USB write so
        consecutive moves blend with continuous E->S velocity and zero USB pause between segments.
        Calls on_each(idx) as each command's Ok arrives. Returns (ok, all_lines)."""
        if not cmds:
            return True, []
        with self.robot_lock:
            if not serial_alive(self.robot):
                raise OSError("robot USB serial port disconnected")
            self.robot.reset_input_buffer()
            payload = ("\n".join(cmds) + "\n").encode()
            self.robot.write(payload)
            all_lines = []
            for idx, cmd in enumerate(cmds):
                lines = []
                end = time.time() + timeout
                got_ok = False
                while time.time() < end:
                    line = self.robot.readline().decode(errors="ignore").strip()
                    if not line:
                        if not serial_alive(self.robot):
                            raise OSError("robot USB serial port disconnected")
                        continue
                    if line.lower().startswith("ok"):
                        got_ok = True
                        break
                    if any(word in line.lower() for word in REFUSED):
                        print(f"  robot: {line}")
                        all_lines.extend(lines + [line])
                        return False, all_lines
                    lines.append(line)
                all_lines.extend(lines)
                if not got_ok:
                    print(f"  ! no Ok for pipelined '{cmd}'")
                    return False, all_lines
                if on_each is not None:
                    on_each(idx)
            return True, all_lines

    def home(self):
        # G01 instead of G28, so the rotation axis (W) never turns
        self.lift()
        x, y, z = HOME_POS
        if self.pos and not reachable(self.pos[0], self.pos[1], z):
            # straight up would leave the working space: come in to the centre first
            self.robot_cmd(f"G01 X{x} Y{y} Z{self.pos[2]:.1f} F{self.feed}")
        self.robot_cmd(f"G01 X{x} Y{y} Z{z} F{self.feed}")
        self.pos = HOME_POS
        self.at_home = True

    def reference(self):
        """G28 on every connect, whatever state the robot was left in: it is the only command that
        sets W's frame, and W_ZERO only holds in it. Then home, and W to neutral (W_ZERO) when a
        finger gripper is mounted. Exits when the robot doesn't do the G28."""
        print("G28: homing every axis, W included")
        ok, reply = self.robot_cmd("G28", timeout=60)
        if not ok:
            raise SystemExit(f"! robot did not do G28 ({reply or 'no Ok'}): W angle unknown, not starting")
        self.pos, self.at_home = None, False
        self.home()
        if isinstance(self.att, FingerGripper):
            print(f"  gripper to W 0 (robot W {W_ZERO:.0f}, perpendicular to the belt)")
            self.robot_cmd(f"G01 W{robot_w(0.0):.1f} F{self.feed}")

    def start(self):
        print("Start: attachment test, homing, W to neutral")
        self.att.startup_test()
        self.home()
        self.robot_cmd(f"G01 W{robot_w(0.0):.1f} F{self.feed}")

    def move_to(self, x, y, z):
        z += self.att.z_offset
        if not reachable(x, y, z):
            print(f"  ! out of range: at Z {z:.0f} the working space is XY radius {max_radius(z):.0f} (Z {Z_MIN}..{HOME_POS[2]})")
            return False
        start = self.pos or (x, y, SAFE_Z)
        travel_z = travel_height(start, (x, y, z))
        steps = []
        if self.pos is None or (start[2] < travel_z and reachable(start[0], start[1], travel_z)):
            steps.append(((start[0], start[1], travel_z), f"G01 Z{travel_z:.1f}"))
        steps.append(((x, y, travel_z), f"G01 X{x:.1f} Y{y:.1f} Z{travel_z:.1f}"))
        if z < travel_z:
            steps.append(((x, y, z), f"G01 Z{z:.1f}"))
        for pos, cmd in steps:
            ok, _ = self.robot_cmd(f"{cmd} F{self.feed}")
            if not ok:
                print("  ! robot did not do it: position unknown, run home")
                self.pos = None
                return False
            self.pos, self.at_home = pos, False
        return True

    def lift(self):
        if self.pos is None:
            self.robot_cmd(f"G01 Z{SAFE_Z:.1f} F{self.feed}")
        elif self.pos[2] < SAFE_Z:
            x, y, _ = self.pos
            z = travel_height(self.pos, self.pos)
            if z > self.pos[2]:
                self.robot_cmd(f"G01 Z{z:.1f} F{self.feed}")
                self.pos = (x, y, z)

    def jog(self):
        """Arrow keys move JOG_STEP_MM in robot X/Y at the current Z until Enter or q."""
        if self.pos is None:
            print("  ! position unknown - run start or home first")
            return
        import termios, tty
        steps = {"\x1b[D": (-1, 0), "\x1b[C": (1, 0), "\x1b[A": (0, 1), "\x1b[B": (0, -1)}
        print(f"  arrows move {JOG_STEP_MM:g} mm (left/right = X, up/down = Y), Enter or q = back")
        print(f"  X {self.pos[0]:.1f}  Y {self.pos[1]:.1f}  Z {self.pos[2]:.1f}")
        fd = sys.stdin.fileno()
        old = termios.tcgetattr(fd)
        try:
            tty.setcbreak(fd)
            while True:
                key = sys.stdin.read(1)
                if key == "\x1b":
                    key += sys.stdin.read(2)
                if key in ("\n", "\r", "q"):
                    return
                if key not in steps:
                    continue
                self.last_activity = time.time()
                dx, dy = steps[key]
                x, y, z = self.pos
                x, y = x + dx * JOG_STEP_MM, y + dy * JOG_STEP_MM
                if not reachable(x, y, z):
                    print(f"  ! out of range (XY radius {max_radius(z):.0f} at Z {z:.0f})")
                    continue
                if not self.robot_cmd(f"G01 X{x:.1f} Y{y:.1f} Z{z:.1f} F{self.feed}")[0]:
                    continue
                self.pos, self.at_home = (x, y, z), False
                print(f"  X {x:.1f}  Y {y:.1f}  Z {z:.1f}")
        finally:
            termios.tcsetattr(fd, termios.TCSADRAIN, old)

    def go_idle(self):
        print(f"\n[idle {IDLE_TIMEOUT:.0f} s] attachment off, homing\n> ", end="")
        self.att.off()
        if not self.at_home:
            self.home()

    def watchdog(self):
        while self.running:
            time.sleep(0.5)
            self.att.heartbeat()
            needs_idle = self.att.is_active or not self.at_home
            if needs_idle and time.time() - self.last_activity > IDLE_TIMEOUT:
                if self.action_lock.acquire(blocking=False):
                    try:
                        self.go_idle()
                    finally:
                        self.action_lock.release()

    def handle(self, line):
        parts = line.split()
        cmd = parts[0].lower()

        if cmd == "start":
            self.start()
        elif cmd == "home":
            self.home()
        elif cmd == "jog":
            self.jog()
        elif cmd == "off":
            self.att.off()
        elif cmd == "belt":
            if len(parts) < 2 or not parts[1].isdigit():
                print("  ? use: belt N   (0..100)")
                return
            self.conv.set(int(parts[1]))
        elif cmd == "g":
            if self.att.grab() is False:
                print("  ! nothing gripped")
        elif cmd == "r":
            self.att.release()
        elif cmd == "a":
            self.att.raw(line[1:].strip())
            return
        elif cmd[0] in "gm" and cmd[1:2].isdigit():
            if not raw_w_ok(line):
                print(f"  ! W only {W_ZERO - W_RANGE:.0f} .. {W_ZERO + W_RANGE:.0f} (robot W), or the cables break")
                return
            ok, lines = self.robot_cmd(line.upper())
            for l in lines if ok else lines[:-1]:   # a refusal was printed already
                print(f"  robot: {l}")
            if cmd[0] == "g":
                self.at_home, self.pos = False, None  # position unknown now
        else:
            try:
                x, y, z = (float(v) for v in parts[:3])
            except ValueError:
                print("  ? use: X Y Z [g|r], g, r, start, home, jog, off, belt N, a TEXT, run FILE, q")
                return
            action = parts[3].lower() if len(parts) > 3 else ""
            if action not in ("", "g", "r"):
                print("  ? action must be g or r")
                return
            if action == "g":
                self.att.prepare_grab()
            if not self.move_to(x, y, z):
                return
            if action == "g":
                if self.att.grab() is False:
                    print("  ! nothing gripped")
                self.lift()
            elif action == "r":
                self.att.release()
                self.lift()
        print("  done")


def run_line(c, line):
    with c.action_lock:
        c.last_activity = time.time()
        try:
            c.handle(line)
        finally:
            c.last_activity = time.time()


def run_file(c, name):
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), name)
    if not os.path.exists(path):
        path = name
    try:
        with open(path) as f:
            lines = [l.split("#")[0].strip() for l in f]
    except OSError:
        print(f"  ! can't open {name}")
        return
    steps = [l for l in lines if l]
    print(f"Running {name} ({len(steps)} steps)")
    for i, line in enumerate(steps, 1):
        print(f"[{i}/{len(steps)}] {line}")
        run_line(c, line)
    print("Sequence finished")


def main():
    att = choose_attachment()
    belt_speed = choose_conveyor_speed()
    if isinstance(att, StepperGripper):
        input("Make sure the gripper is fully OPEN, then press Enter ...")
    conv = Conveyor()
    robot = find_devices(att, conv)
    if conv.ser:
        conv.set(belt_speed)
    c = Controller(robot, att, conv, feed=MANUAL_FEED)
    c.reference()
    threading.Thread(target=c.watchdog, daemon=True).start()
    print(__doc__)
    try:
        while True:
            line = input("> ").split("#")[0].strip()
            if not line:
                continue
            if line.lower() == "q":
                break
            if line.lower().startswith("run "):
                run_file(c, line[4:].strip().strip('"'))
                continue
            run_line(c, line)
    except KeyboardInterrupt:
        pass
    finally:
        c.running = False
        with c.action_lock:
            try:
                conv.set(0)
            except Exception as e:
                print(f"  ! conveyor stop failed: {e}")
            try:
                att.off()
            except Exception as e:
                print(f"  ! attachment off failed: {e}")
            att.close()
        robot.close()
        if att.ser:
            att.ser.close()
        if conv.ser and conv.ser is not att.ser:
            conv.ser.close()
        print("Attachment off, conveyor stopped. Bye.")


if __name__ == "__main__":
    main()

