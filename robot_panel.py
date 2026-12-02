"""The touchscreen menu's robot controls, run inside kiosk.py: Home, X/Y/Z jog, gripper open/close, and
Start belt_pick.py.

Home and jog hold the robot's port (and the Uno's, and the valve's GPIO line) in this process; Start releases them and runs
belt_pick.py in a pseudo-terminal, answering its questions itself:
  attachment   PANEL_ATTACHMENT (the pneumatic gripper)
  fingers      the operator's yes/no from the screen; with yes, belt_pick.reset_height's z jog gets its
               keys (+ - ] [ Enter) from the screen's buttons (Panel.key)
  conveyor     the speed from the screen's slider (%)
Its output goes to belt_pick_screen.log and the last lines to the screen; every line also goes to
`stats` (line_stats.LineStats: picks and skips for the front page). STOP (robot_stop.py) stops
it like Ctrl-C; Panel.cancel drops queued jogs (a move already sent still finishes).

Home = Controller.reference (G28, home, W to neutral), because only then are position and W known.
Jogs move JOG_STEP_MM in robot X, Y or Z at JOG_FEED and JOG_ACCEL, only when the position is known, and
`jog_target` refuses targets outside controller.WORKSPACE, above home, or lower than JOG_FLOOR_MM above
the highest belt touch (no side walls on the rig since 2026-11-26).
The ports are released after IDLE_RELEASE_S without a command (position forgotten: Home again).
A G01's A (acceleration) stays in force for every later move (Delta X S V5 G-code reference), so
before letting the robot go (Start, idle) `_release` sends M502, which reloads the saved motion
settings (answered Ok, or "Init Success!" when the robot re-initialises); Start is refused if neither comes, so belt_pick never runs at jog acceleration.
Open / Close switch the gripper (att.release / att.grab); they connect without homing if needed.
Power off (admin mode): refused while belt_pick.py (or belt_follow.py) runs; otherwise stops a live.py
recording, releases the ports like Start (conveyor stop, valve off, M502) and runs POWEROFF
(systemctl poweroff: logind allows it without a password from the logged-in desktop session).
"""
import json
import os
import pty
import queue
import subprocess
import urllib.request
import sys
import threading
import time
from pathlib import Path

import controller as ctl
import robot_calibration as rc
import robot_stop

ROOT = Path(__file__).resolve().parent
PANEL_ATTACHMENT = ctl.PneumaticGripper
JOG_STEP_MM = 10.0       # one arrow press, robot units
JOG_FEED = ctl.MANUAL_FEED   # 200 mm/s
M502_TIMEOUT_S = 15.0    # 5 s got no Ok once (2026-11-17, right after Home); the retry was Ok
M502_DONE = ("init success",)   # the first M502 after jogs re-initialises and answers "Init Success!", no Ok (2026-11-17)
JOG_ACCEL = 1000         # mm/s^2 for jogs (operator 2026-11-17: jogging was bumpy); undone by M502 in _release
JOG_FLOOR_MM = 5.0       # jogs stay this far above the highest belt touch in robot_cal.json
IDLE_RELEASE_S = 300.0   # release the robot and Uno ports after this long without a command
LOG = ROOT / "belt_pick_screen.log"
OUTPUT_LINES = 8         # belt_pick output lines sent to the screen
HEIGHT_START = "Jog z down until the fingertips just touch"   # belt_pick.reset_height's prompt
HEIGHT_DONE = "heights moved"                                  # ... and its result line
KEYS = {"+", "-", "]", "[", "\n"}                              # what the screen may send during it
KEY_GAP_S = 0.5          # height jog: a key is passed on only after belt_pick printed the last one's
KEY_WAIT_S = 3.0         # result and KEY_GAP_S has passed (fast taps otherwise wait in the pty and run
                         # one after another); a key with no result in KEY_WAIT_S unblocks
NO_ANSWER = "no Ok for"  # controller.robot_cmd's line when the robot doesn't answer
POWEROFF = ["systemctl", "poweroff"]
LIVE = "http://127.0.0.1:8770"


def jog_target(pos, axis, sign, floor_z=None, step=JOG_STEP_MM):
    """Robot (X, Y, Z) one jog step from pos along axis ("x" / "y" / "z"), sign +1 / -1.
    Returns (target, None), or (None, reason) when the target isn't allowed."""
    new = list(pos)
    new["xyz".index(axis)] += sign * step
    new = tuple(new)
    if new[2] > ctl.HOME_POS[2] + 1e-6:
        return None, "already at the top"
    if floor_z is not None and new[2] < floor_z - 1e-6:
        return None, f"lowest jog is Z {floor_z:.0f} ({JOG_FLOOR_MM:.0f} mm above the belt)"
    if new[2] < ctl.Z_MIN - 1e-6:
        return None, f"lowest allowed Z is {ctl.Z_MIN:.0f}"
    if not ctl.reachable(*new):
        return None, f"outside the working space (radius {ctl.max_radius(new[2]):.0f} at Z {new[2]:.0f})"
    return new, None


class Answers:
    """Replies to belt_pick.py's questions, each answered once. `reply(pending)` takes the output line
    still being written (a prompt has no newline yet) and returns what to type, or None."""

    def __init__(self, swapped, belt_pct, attachment=PANEL_ATTACHMENT, check=False):
        self.prompts = (
            ("attachment", lambda t: t.rstrip().endswith("Number:"), f"{ctl.ATTACHMENTS.index(attachment) + 1}\n"),
            ("fingers", lambda t: "swapped since the last run?" in t, "y\n" if swapped else "n\n"),
            ("check", lambda t: "Run the start check" in t, "y\n" if check else "n\n"),
            ("belt", lambda t: t.startswith("Conveyor speed"), f"{int(belt_pct)}\n"),
        )
        self.done = set()

    def reply(self, pending):
        for name, match, answer in self.prompts:
            if name not in self.done and match(pending):
                self.done.add(name)
                return answer
        return None


class Panel:
    def __init__(self, notify, script=ROOT / "belt_pick.py", python=sys.executable, poweroff=POWEROFF, stats=None):
        """notify(state dict) is called from worker threads after every change."""
        self.notify = notify
        self.stats = stats
        self.poweroff_cmd = poweroff
        self.script, self.python = Path(script), python
        self.jobs = queue.Queue()
        self.c = None
        self.accel_changed = False   # a jog set A: M502 before anyone else uses the robot
        self.belt_z = None    # highest belt touch in robot_cal.json
        self.floor_z = None   # lowest jog Z; None without robot_cal.json (jogging off)
        self.belt_override = False   # admin override: allow jogging down to ctl.Z_MIN to set a new belt height
        self.coord_check = False     # admin overlay on camera stream showing predicted robot movement
        self._pose_pushed = False
        self._load_floor()
        self.proc = self.master = None
        self.lines, self.pending = [], ""
        self.height_mode = False
        self.key_sent_at, self.key_answered = 0.0, True
        self.busy = None   # what the worker is doing, for the screen
        self.msg = ""
        self.last_used = time.time()
        threading.Thread(target=self._worker, daemon=True).start()

    # ---- called from the GTK thread ----
    def submit(self, cmd):
        if cmd.get("cmd") == "key":
            return self.key(cmd.get("key", ""))
        if cmd.get("cmd") == "state":
            return self._send()
        if cmd.get("cmd") == "jog" and self.jobs.qsize() >= 2:
            return   # don't pile up taps
        self.jobs.put(cmd)

    def cancel(self):
        """STOP: drop queued jogs/homes. Returns how many were dropped."""
        n = 0
        while True:
            try:
                self.jobs.get_nowait()
                n += 1
            except queue.Empty:
                return n

    def key(self, k):
        """Height jog key from the screen; dropped while the last one is unanswered (see KEY_GAP_S).
        Returns True when passed on."""
        if not (self.running() and self.height_mode and k in KEYS):
            return False
        since = time.time() - self.key_sent_at
        if since < KEY_GAP_S or (not self.key_answered and since < KEY_WAIT_S):
            return False
        self.key_sent_at, self.key_answered = time.time(), False
        os.write(self.master, k.encode())
        return True

    def running(self):
        return self.proc is not None and self.proc.poll() is None

    # ---- worker ----
    def _send(self, **changes):
        for k, v in changes.items():
            setattr(self, k, v)
        self.notify({
            "connected": self.c is not None,
            "pos": None if self.c is None or self.c.pos is None else [round(v, 1) for v in self.c.pos],
            "busy": self.busy, "msg": self.msg, "running": self.running(),
            "height_mode": self.height_mode, "lines": self.lines[-OUTPUT_LINES:],
            "belt_override": self.belt_override,
            "belt_z": self.belt_z,
            "floor_z": None if self.floor_z is None else round(self.floor_z, 1),
            "coord_check": self.coord_check,
        })

    def _worker(self):
        while True:
            try:
                cmd = self.jobs.get(timeout=5)
            except queue.Empty:
                if self.c is not None and time.time() - self.last_used > IDLE_RELEASE_S:
                    self.belt_override = False
                    self.coord_check = False
                    self._push_pose(active=False)
                    ok = self._release()
                    self._send(msg="Robot port released (idle): Home before jogging" if ok else
                               "! robot didn't confirm its acceleration reset (M502): power-cycle it before belt_pick")
                continue
            self.last_used = time.time()
            try:
                {"home": self._home, "jog": self._jog, "start": self._start, "grip": self._grip,
                 "poweroff": self._poweroff, "belt_override": self._belt_override,
                 "set_belt": self._set_belt, "coord_check": self._coord_check}[cmd["cmd"]](cmd)
            except KeyError:
                self._send(msg=f"unknown command {cmd.get('cmd')}")
            except BaseException as e:   # find_devices raises SystemExit when the robot isn't found
                if isinstance(e, KeyboardInterrupt):
                    raise
                self._send(busy=None, msg=f"! {e}")

    def _others(self):
        runs = [r for r in robot_stop.find_runs() if not (self.proc and r["pid"] == self.proc.pid)]
        return ", ".join(r["script"] for r in runs) or None

    def _drop_dead(self):
        """If the robot's USB port vanished (e.g. ttyACM0 -> ttyACM1), close the stale handle cleanly."""
        if self.c is not None and not ctl.serial_alive(self.c.robot):
            print("  ! robot USB port disconnected: releasing stale handle", flush=True)
            self.accel_changed = False
            self._release()

    def _home(self, _cmd):
        if self.running() or self._others():
            return self._send(msg=f"{'belt_pick.py' if self.running() else self._others()} is running: STOP it first")
        self._drop_dead()
        for attempt in (1, 2):
            if self.c is None:
                self._send(busy="Connecting to the robot", msg="")
                self._connect()
            self._send(busy="Homing (G28)", msg="")
            try:
                self.c.reference()
                if self.coord_check:
                    self._push_pose(pos=self.c.pos, active=True)
                self._send(busy=None, msg="Homed")
                return
            except (SystemExit, OSError, Exception) as e:
                dead = self.c is None or not ctl.serial_alive(self.c.robot) or isinstance(e, OSError)
                if dead:
                    self.accel_changed = False
                self._release()
                if attempt == 1 and dead:
                    print(f"  ! home lost USB port ({e}); reconnecting once...", flush=True)
                    time.sleep(0.5)
                    continue
                raise RuntimeError(str(e)) from None

    def _load_floor(self):
        cal = rc.RobotCal.load()
        if cal is None:
            self.belt_z = None
            self.floor_z = None
        else:
            top = max(z for _, z in cal.z_profile)
            self.belt_z = round(top, 1)
            self.floor_z = top + JOG_FLOOR_MM

    def _connect(self):
        att, conv = PANEL_ATTACHMENT(), ctl.Conveyor()
        robot = ctl.find_devices(att, conv)
        self.c = ctl.Controller(robot, att, conv)
        self._load_floor()

    def _release(self):
        """Gripper off, conveyor stop, acceleration back (M502), close the ports.
        Returns False when the acceleration could not be put back."""
        c, self.c = self.c, None
        if c is None:
            return True
        restored = True
        if self.accel_changed:
            if not ctl.serial_alive(c.robot):
                restored, self.accel_changed = False, False
                print("  M502 skipped: robot USB port already disconnected", flush=True)
            else:
                try:
                    restored, reply = c.robot_cmd("M502", timeout=M502_TIMEOUT_S, done=M502_DONE)
                    print(f"  M502 (saved motion settings back): {'Ok' if restored else 'NO OK'} {reply}", flush=True)
                except OSError as e:
                    restored = False
                    print(f"  M502 failed ({e})", flush=True)
                self.accel_changed = not restored
        for name, f in (("conveyor stop", lambda: c.conv.set(0) if c.conv.ser else None), ("gripper off", c.att.off), ("valve line", c.att.close)):
            try:
                f()
            except Exception as e:
                print(f"  ! {name} failed: {e}", flush=True)
        for s in {id(x): x for x in (c.robot, c.att.ser, c.conv.ser) if x is not None}.values():
            try:
                s.close()
            except Exception:
                pass
        return restored

    def _jog(self, cmd):
        if self.running():
            return self._send(msg="belt_pick.py is running: STOP it first")
        self._drop_dead()
        if self.c is None or self.c.pos is None:
            return self._send(msg="Home the robot first")
        if not self.belt_override and self.floor_z is None:
            return self._send(msg=f"no {rc.CAL_FILE.name}: jogging off (belt height unknown)")
        try:
            step = float(cmd.get("step", JOG_STEP_MM))
        except (TypeError, ValueError):
            step = JOG_STEP_MM
        if not (0.5 <= step <= 20.0):
            step = JOG_STEP_MM
        floor = None if self.belt_override else self.floor_z
        target, why = jog_target(self.c.pos, cmd["axis"], 1 if cmd["dir"] > 0 else -1, floor, step=step)
        if target is None:
            return self._send(msg=f"Not moved: {why}")
        x, y, z = target
        if self.coord_check:
            self._push_pose(pos=target, from_pos=self.c.pos, axis=cmd["axis"],
                            direction=1 if cmd["dir"] > 0 else -1, step=step, active=True)
        self.accel_changed = True
        try:
            ok, reply = self.c.robot_cmd(f"G01 X{x:.1f} Y{y:.1f} Z{z:.1f} F{JOG_FEED} A{JOG_ACCEL}")
        except OSError as e:
            self.accel_changed = False
            self._release()
            return self._send(msg=f"! robot USB disconnected ({e}): Home again")
        if not ok:
            self.c.pos = None
            return self._send(msg=f"! robot refused ({' '.join(reply) or 'no Ok'}): Home again")
        self.c.pos, self.c.at_home = target, False
        self._send(msg="")

    def _grip(self, cmd):
        """cmd["close"] True closes the gripper, False opens it."""
        if self.running() or self._others():
            return self._send(msg="belt_pick.py is running: STOP it first")
        self._drop_dead()
        if self.c is None:
            self._send(busy="Connecting to the robot", msg="")
            self._connect()
        (self.c.att.grab if cmd.get("close") else self.c.att.release)()
        self._send(busy=None, msg="Gripper closed" if cmd.get("close") else "Gripper open")

    def _post_pose(self, payload):
        try:
            req = urllib.request.Request(
                LIVE + "/robot_pose",
                data=json.dumps(payload).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            urllib.request.urlopen(req, timeout=0.5).read()
        except Exception:
            pass

    def _push_pose(self, pos=None, from_pos=None, axis=None, direction=None, step=None, active=None):
        if active is None:
            active = self.coord_check
        if not active and not self._pose_pushed:
            return
        self._pose_pushed = bool(active)
        payload = {"active": False, "clear": True} if not active else {
            "active": True,
            "pos": None if pos is None else [round(float(v), 1) for v in pos],
            "from_pos": None if from_pos is None else [round(float(v), 1) for v in from_pos],
            "axis": axis,
            "dir": direction,
            "step": step,
        }
        threading.Thread(target=self._post_pose, args=(payload,), daemon=True).start()

    def _coord_check(self, cmd):
        enabled = bool(cmd.get("enabled"))
        self.coord_check = enabled
        pos = self.c.pos if self.c is not None else None
        self._push_pose(pos=pos, active=enabled)
        self._send(msg="Coordinate check on: tap X+/X-/Y+/Y- and compare with the camera arrow" if enabled else "")

    def _belt_override(self, cmd):
        enabled = bool(cmd.get("enabled"))
        if enabled and (self.running() or self._others()):
            return self._send(msg=f"{'belt_pick.py' if self.running() else self._others()} is running: STOP it first")
        self.belt_override = enabled
        msg = (f"Belt limit off: Z can jog down to Z {ctl.Z_MIN:.0f}. Move slowly and tap Set belt here."
               if enabled else "Belt limit restored")
        self._send(msg=msg)

    def _set_belt(self, _cmd):
        if self.running() or self._others():
            return self._send(msg=f"{'belt_pick.py' if self.running() else self._others()} is running: STOP it first")
        self._drop_dead()
        if self.c is None or self.c.pos is None:
            return self._send(msg="Home the robot first")
        if not self.belt_override:
            return self._send(msg="Enable Override belt limit first")
        cal = rc.RobotCal.load()
        if cal is None:
            return self._send(msg=f"no {rc.CAL_FILE.name}: run robot_calibration.py first")
        x, y, z = self.c.pos
        dz = z - cal.z_at(x, y)
        cal.shift_z(dz)
        cal.save()
        self._load_floor()
        self.belt_override = False
        lift_z = min(ctl.HOME_POS[2], z + JOG_FLOOR_MM)
        lifted = ""
        if lift_z > z + 1e-6 and ctl.reachable(x, y, lift_z):
            self.accel_changed = True
            try:
                ok, _ = self.c.robot_cmd(f"G01 X{x:.1f} Y{y:.1f} Z{lift_z:.1f} F{JOG_FEED} A{JOG_ACCEL}")
                if ok:
                    self.c.pos = (x, y, lift_z)
                    lifted = f" · lifted {lift_z - z:.0f} mm"
            except OSError as e:
                self.accel_changed = False
                self._release()
                return self._send(msg=f"Belt saved at Z {z:.1f} ({dz:+.1f} mm), but robot USB disconnected ({e})")
        self._send(msg=f"Belt saved at Z {z:.1f} ({dz:+.1f} mm · lowest jog Z {self.floor_z:.0f}){lifted}")

    def _start(self, cmd):
        if self.running():
            return self._send(msg="belt_pick.py is already running")
        if self._others():
            return self._send(msg=f"{self._others()} is running (terminal?): STOP it first")
        if self.accel_changed and self.c is None:   # an earlier M502 failed: try again
            self._connect()
        self.belt_override = False
        self.coord_check = False
        self._push_pose(active=False)
        if not self._release():   # belt_pick needs the robot and Uno ports
            return self._send(msg="! robot didn't confirm its acceleration reset (M502): power-cycle it before Start")
        answers = Answers(bool(cmd.get("swapped")), max(0, min(100, int(cmd.get("belt", 0)))),
                          check=bool(cmd.get("check", False)))
        master, slave = pty.openpty()
        argv = [self.python, "-u", str(self.script)]
        if cmd.get("push_edges"):
            argv.append("--push-edges")
        self.proc = subprocess.Popen(argv, cwd=self.script.parent,
                                     stdin=slave, stdout=slave, stderr=slave, start_new_session=True,
                                     env=dict(os.environ, PYTHONUNBUFFERED="1"))
        os.close(slave)
        self.master = master
        if self.stats:
            self.stats.start_run()
        self._send(busy=None, msg="", lines=[], pending="", height_mode=False, key_answered=True)
        threading.Thread(target=self._read, args=(self.proc, master, answers), daemon=True).start()

    def _poweroff(self, _cmd):
        if self.running() or self._others():
            return self._send(msg=f"! {'belt_pick.py' if self.running() else self._others()} is running: STOP it before turning off")
        self.belt_override = False
        self.coord_check = False
        self._push_pose(active=False)
        self._send(busy="Turning off", msg="")
        try:   # a recording's last pictures are written by live.py's writer thread; give it a moment
            urllib.request.urlopen(urllib.request.Request(LIVE + "/record/stop", method="POST", data=b""), timeout=2).read()
            time.sleep(1.0)
        except Exception:
            pass
        if not self._release():
            print("  M502 not confirmed before power-off (the robot reloads its settings at power-up anyway)", flush=True)
        print(time.strftime("%Y-%m-%d %H:%M:%S"), "power off:", " ".join(self.poweroff_cmd), flush=True)
        result = subprocess.run(self.poweroff_cmd, capture_output=True, text=True)
        if result.returncode != 0:
            self._send(busy=None, msg=f"! power off failed: {(result.stderr or result.stdout).strip() or result.returncode}")

    def _read(self, proc, master, answers):
        with open(LOG, "a", encoding="utf-8") as log:
            log.write(f"\n===== {time.strftime('%Y-%m-%d %H:%M:%S')} started from the touchscreen =====\n")
            while True:
                try:
                    data = os.read(master, 4096)
                except OSError:   # EIO: the process ended
                    break
                if not data:
                    break
                text = data.decode(errors="ignore")
                log.write(text)
                log.flush()
                self._feed(text, answers, master)
            code = proc.wait()
        os.close(master)
        if self.stats:
            self.stats.end_run(code)
        try:
            urllib.request.urlopen(urllib.request.Request(LIVE + "/sort_record/stop", method="POST", data=b"{}"), timeout=2).read()
        except Exception:
            pass
        self._load_floor()
        self._send(height_mode=False, msg=self.msg if self.msg.startswith("!") else f"belt_pick.py ended (exit {code})")

    def _feed(self, text, answers, master):
        """Split output into lines, answer prompts, follow the finger-swap height jog."""
        self.pending += text.replace("\r\n", "\n").replace("\r", "\n")
        *done, self.pending = self.pending.split("\n")
        for line in done:
            if self.stats:
                self.stats.line(line)
            if line.strip():
                self.key_answered = True
            if NO_ANSWER in line:
                self.msg = "! The robot stopped answering: press STOP, power-cycle the robot, then Start again"
            if HEIGHT_START in line:
                self.height_mode = True
            elif HEIGHT_DONE in line:
                self.height_mode = False
            if line.strip():
                self.lines = (self.lines + [line])[-50:]
        answer = answers.reply(self.pending)
        if answer:
            os.write(master, answer.encode())
        self._send()
