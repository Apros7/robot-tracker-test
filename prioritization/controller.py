"""
Delta X S controller with exchangeable attachments + conveyor belt.

pip install pyserial
Close Delta X Software first (only one program can hold the robot's COM port).
Run from the VS Code terminal:  python delta_control.py

At startup you choose the attachment (suction cup, stepper gripper, ...)
and the conveyor speed. The conveyor runs from the gripper Arduino (CNC shield, D11),
so that Arduino must be plugged in for the conveyor to work.

Commands (same for every attachment):
  start          home robot + short attachment test
  X Y Z          move there (lift to safe height, move, lower)
  X Y Z g        move there, grab, lift
  X Y Z r        move there, release, lift
  g / r          grab / release at current position
  home           go to home position (no W rotation)
  off            attachment off (vacuum off / gripper open)
  belt N         conveyor speed N % (0..100), belt 0 = stop
  a TEXT         send TEXT raw to the attachment Arduino (e.g.  a +  or  a 5)
  G... / M...    raw G-code straight to the robot
  run FILE       run a sequence file line by line (e.g. run pick_place.txt)
  q              quit (attachment off, conveyor stop)
  # ...          comment, ignored

After 30 s without commands: attachment off, robot goes home (conveyor keeps running).
"""
import os
import re
import sys
import threading
import time

import serial
import serial.tools.list_ports

# ---------------- settings ----------------
BAUD = 115200
ROBOT_PORT = None      # e.g. "COM5" - set to skip auto-detection of the robot
HOME_POS = (2.5, 5.5, -730.0)
SAFE_Z = -740.0        # travel height
Z_MIN = -950.0         # lowest allowed Z for "X Y Z" moves - set from your table!
XY_MAX = 300.0         # max distance from center in XY for "X Y Z" moves
FEED = 900
IDLE_TIMEOUT = 45.0    # s
GRIPPER_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "gripper")  # ~/gripper
SERVO_ADAPTER = (0x1A86, 0x55D3)   # CH343 of the servo gripper's Bus Servo Adapter
# ------------------------------------------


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
        # /dev/ttyUSB0 is the robot's CH340 and /dev/ttyACM0 the Arduino Uno - never pass those.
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


ATTACHMENTS = [SuctionCup, StepperGripper, ServoGripper, NoAttachment]


# =================== conveyor ===================
# Lives on the gripper Arduino (BTS7960 on D11). Shares that serial port + lock.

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
                print("  -> conveyor (gripper Arduino, gripper not used)")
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

class Controller:
    def __init__(self, robot_ser, att, conv):
        self.robot = robot_ser
        self.att = att
        self.conv = conv
        self.robot_lock = threading.Lock()
        self.action_lock = threading.Lock()
        self.pos = None
        self.at_home = False
        self.last_activity = time.time()
        self.running = True

    def robot_cmd(self, cmd, timeout=30):
        with self.robot_lock:
            self.robot.reset_input_buffer()
            self.robot.write((cmd + "\n").encode())
            lines = []
            end = time.time() + timeout
            while time.time() < end:
                line = self.robot.readline().decode(errors="ignore").strip()
                if not line:
                    continue
                if line.lower().startswith("ok"):
                    return True, lines
                if "unknown" in line.lower():
                    print(f"  robot: {line}")
                    return False, lines
                lines.append(line)
            print(f"  ! no Ok for '{cmd}'")
            return False, lines

    def home(self):
        # G01 instead of G28, so the rotation axis (W) never turns
        self.lift()
        x, y, z = HOME_POS
        self.robot_cmd(f"G01 X{x} Y{y} Z{z} F{FEED}")
        self.pos = HOME_POS
        self.at_home = True

    def start(self):
        print("Start: attachment test, homing")
        self.att.startup_test()
        self.home()

    def move_to(self, x, y, z):
        if z < Z_MIN or z > HOME_POS[2] or (x * x + y * y) ** 0.5 > XY_MAX:
            print(f"  ! out of range (Z {Z_MIN}..{HOME_POS[2]}, XY radius {XY_MAX})")
            return False
        z += self.att.z_offset
        cur_z = self.pos[2] if self.pos else SAFE_Z
        travel_z = max(SAFE_Z, cur_z, z)
        if self.pos is None or cur_z < travel_z:
            self.robot_cmd(f"G01 Z{travel_z:.1f} F{FEED}")
        self.robot_cmd(f"G01 X{x:.1f} Y{y:.1f} Z{travel_z:.1f} F{FEED}")
        if z < travel_z:
            self.robot_cmd(f"G01 Z{z:.1f} F{FEED}")
        self.pos = (x, y, z)
        self.at_home = False
        return True

    def lift(self):
        if self.pos is None:
            self.robot_cmd(f"G01 Z{SAFE_Z:.1f} F{FEED}")
        elif self.pos[2] < SAFE_Z:
            x, y, _ = self.pos
            self.robot_cmd(f"G01 Z{SAFE_Z:.1f} F{FEED}")
            self.pos = (x, y, SAFE_Z)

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
            ok, lines = self.robot_cmd(line.upper())
            for l in lines:
                print(f"  robot: {l}")
            if cmd[0] == "g":
                self.at_home, self.pos = False, None  # position unknown now
        else:
            try:
                x, y, z = (float(v) for v in parts[:3])
            except ValueError:
                print("  ? use: X Y Z [g|r], g, r, start, home, off, belt N, a TEXT, run FILE, q")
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
    c = Controller(robot, att, conv)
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
        robot.close()
        if att.ser:
            att.ser.close()
        if conv.ser and conv.ser is not att.ser:
            conv.ser.close()
        print("Attachment off, conveyor stopped. Bye.")


if __name__ == "__main__":
    main()

