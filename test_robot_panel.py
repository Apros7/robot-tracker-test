import os
import sys
import tempfile
import textwrap
import threading
import time
import tty
import unittest
from pathlib import Path
from unittest import mock

import controller as ctl
import robot_panel

# Stands in for belt_pick.py: the same prompts in the same order, the height jog read key by key in
# cbreak mode like belt_pick.read_key, and the answers printed at the end.
FAKE_BELT_PICK = textwrap.dedent('''
    import sys, termios, tty
    print("Which attachment is mounted?")
    att = input("Number: ")
    swapped = input("Have the gripper fingers been swapped since the last run? [y/N] ")
    keys = ""
    if swapped.startswith("y"):
        print("Belt middle, 30 mm above the old height Z-856.0. Jog z down until the fingertips just touch the belt.")
        fd = sys.stdin.fileno(); old = termios.tcgetattr(fd)
        try:
            tty.setcbreak(fd)
            while True:
                k = sys.stdin.read(1)
                if k in ("\\n", "\\r"):
                    break
                keys += k
                print("  Z" + k, flush=True)   # belt_pick prints every move's result
        finally:
            termios.tcsetattr(fd, termios.TCSADRAIN, old)
        print("  heights moved -3.0 mm")
    belt = input("Conveyor speed 0-100 % (Enter = off): ")
    print(f"RESULT att={att} swapped={swapped} keys={keys} belt={belt}")
''')


class JogTargetTest(unittest.TestCase):
    def test_steps_along_the_axis(self):
        self.assertEqual(robot_panel.jog_target((0, 0, -800), "x", 1), ((10, 0, -800), None))
        self.assertEqual(robot_panel.jog_target((0, 0, -800), "y", -1), ((0, -10, -800), None))
        self.assertEqual(robot_panel.jog_target((0, 0, -800), "z", -1), ((0, 0, -810), None))

    def test_refuses_above_home(self):
        target, why = robot_panel.jog_target(ctl.HOME_POS, "z", 1)
        self.assertIsNone(target)
        self.assertIn("top", why)

    def test_refuses_below_the_floor(self):
        target, why = robot_panel.jog_target((0, 0, -845), "z", -1, floor_z=-851)
        self.assertIsNone(target)
        self.assertIn("-851", why)
        self.assertEqual(robot_panel.jog_target((0, 0, -840), "z", -1, floor_z=-851)[0], (0, 0, -850))

    def test_refuses_outside_the_working_space(self):
        target, why = robot_panel.jog_target((0, -110, ctl.HOME_POS[2]), "y", -1)   # -Y: narrowest at the top (116)
        self.assertIsNone(target)
        self.assertIn("working space", why)

    def test_no_walls_any_more(self):
        # the side walls are gone (2026-11-26): a jog to the belt edge is only limited by the working space
        self.assertEqual(robot_panel.jog_target((0, 95, -800), "y", 1)[0], (0, 105, -800))


class AnswersTest(unittest.TestCase):
    def test_each_prompt_once(self):
        a = robot_panel.Answers(swapped=True, belt_pct=40)
        self.assertEqual(a.reply("Number: "), f"{ctl.ATTACHMENTS.index(ctl.PneumaticGripper) + 1}\n")
        self.assertIsNone(a.reply("Number: "))
        self.assertEqual(a.reply("Have the gripper fingers been swapped since the last run? [y/N] "), "y\n")
        self.assertEqual(a.reply("Run the start check (edges and belt middle)? [y/N] "), "n\n")
        self.assertEqual(robot_panel.Answers(swapped=False, belt_pct=40, check=True).reply("Run the start check (edges and belt middle)? [y/N] "), "y\n")
        self.assertEqual(a.reply("Conveyor speed 0-100 % (Enter = off): "), "40\n")
        self.assertIsNone(a.reply("Conveyor speed 0-100 % (Enter = off): "))

    def test_walls_question_is_not_answered(self):
        # belt_pick.py no longer asks it; an old belt_pick that does is left waiting, not answered wrong
        self.assertIsNone(robot_panel.Answers(False, 0).reply("Are the side walls on the belt? [Y/n] "))

    def test_no_swap(self):
        self.assertEqual(robot_panel.Answers(False, 0).reply("... swapped since the last run? [y/N] "), "n\n")

    def test_other_output_not_answered(self):
        self.assertIsNone(robot_panel.Answers(False, 50).reply("Checking /dev/ttyUSB0 ..."))


class StartTest(unittest.TestCase):
    """Start against FAKE_BELT_PICK in a real pseudo-terminal."""

    def run_fake(self, swapped, keys=""):
        states = []
        with tempfile.TemporaryDirectory() as d:
            script = Path(d) / "belt_pick.py"
            script.write_text(FAKE_BELT_PICK)
            with mock.patch.object(robot_panel, "LOG", Path(d) / "screen.log"):
                p = robot_panel.Panel(states.append, script=script, python=sys.executable)
                p.submit({"cmd": "start", "swapped": swapped, "belt": 55})
                end = time.time() + 10
                sent = False
                while time.time() < end and not any("ended" in s["msg"] for s in states):
                    if keys and not sent and p.height_mode:
                        for k in keys:   # each one once the last one was answered and KEY_GAP_S passed
                            t_end = time.time() + 3
                            while k in robot_panel.KEYS and not p.key(k) and time.time() < t_end:
                                time.sleep(0.05)
                        sent = True
                    time.sleep(0.05)
                log = (Path(d) / "screen.log").read_text()
        return states, log

    def test_answers_without_swap(self):
        states, log = self.run_fake(False)
        self.assertIn("RESULT att=5 swapped=n keys= belt=55", "\n".join(states[-1]["lines"]))
        self.assertIn("exit 0", states[-1]["msg"])
        self.assertFalse(any(s["height_mode"] for s in states))
        self.assertIn("started from the touchscreen", log)

    def test_height_jog_keys_reach_belt_pick(self):
        states, _ = self.run_fake(True, keys=["+", "-", "[", "x", "\n"])   # "x" isn't a jog key: dropped
        self.assertIn("RESULT att=5 swapped=y keys=+-[ belt=55", "\n".join(states[-1]["lines"]))
        self.assertTrue(any(s["height_mode"] for s in states))
        self.assertFalse(states[-1]["height_mode"])


class KeyThrottleTest(unittest.TestCase):
    def test_fast_taps_dropped_until_answered(self):
        p = robot_panel.Panel(lambda s: None)
        p.proc = mock.Mock(poll=lambda: None)
        p.height_mode = True
        master, slave = os.openpty()
        tty.setraw(slave)   # read the keys without waiting for a newline
        p.master = master
        try:
            self.assertTrue(p.key("-"))
            self.assertFalse(p.key("-"))   # too soon, and no result yet
            p.key_sent_at -= robot_panel.KEY_GAP_S
            self.assertFalse(p.key("-"))   # gap passed, but still unanswered
            p._feed("  Z-836.0\n", robot_panel.Answers(False, 0), master)
            self.assertTrue(p.key("-"))
            got = b""
            while len(got) < 2:   # the two writes can arrive in separate reads
                got += os.read(slave, 10)
            self.assertEqual(got, b"--")
        finally:
            os.close(master); os.close(slave)

    def test_silent_robot_shown(self):
        p = robot_panel.Panel(lambda s: None)
        master, slave = os.openpty()
        try:
            p._feed("  ! no Ok for 'G01 X0 Y30 Z-840'\n", robot_panel.Answers(False, 0), master)
        finally:
            os.close(master); os.close(slave)
        self.assertTrue(p.msg.startswith("! The robot stopped answering"))


class FakeAtt:
    ser = None
    def __init__(self): self.calls = []
    def off(self): self.calls.append("off")
    def grab(self): self.calls.append("grab")
    def release(self): self.calls.append("release")
    def close(self): self.calls.append("close")


class FakeConv:
    ser = None
    def set(self, pct): pass


class FakeController:
    def __init__(self, m502_ok=True):
        self.pos, self.at_home = (0.0, 0.0, -800.0), False
        self.att, self.conv, self.robot = FakeAtt(), FakeConv(), None
        self.sent, self.m502_ok = [], m502_ok
    def robot_cmd(self, cmd, timeout=30, done=()):
        self.sent.append(cmd)
        if cmd == "M502" and self.m502_ok == "init":   # the reply seen 2026-11-17 instead of Ok
            return any("init success!".startswith(d) for d in done), ["Init Success!"]
        return (self.m502_ok if cmd == "M502" else True), []


def wait_for(states, pred, seconds=3):
    end = time.time() + seconds
    while time.time() < end:
        if states and pred(states[-1]):
            return states[-1]
        time.sleep(0.02)
    raise AssertionError(f"no matching state in {states[-3:]}")


class RobotTest(unittest.TestCase):
    def panel(self, c, poweroff=("false",)):
        """Never the real POWEROFF: a test that sends "poweroff" would shut the Jetson down."""
        states = []
        p = robot_panel.Panel(states.append, poweroff=list(poweroff))
        p.c, p.floor_z = c, -851.0
        return p, states

    def test_poweroff_stops_recording_releases_the_ports_then_runs_the_command(self):
        marker = Path(tempfile.mkdtemp()) / "off"
        c = FakeController()
        p, states = self.panel(c, poweroff=(sys.executable, "-c", f"open({str(marker)!r}, 'w').write('off')"))
        with mock.patch.object(robot_panel.urllib.request, "urlopen") as urlopen, \
                mock.patch.object(robot_panel.robot_stop, "find_runs", return_value=[]), \
                mock.patch.object(robot_panel.time, "sleep"):
            p.submit({"cmd": "poweroff"})
            end = time.time() + 3
            while not marker.exists() and time.time() < end:
                time.sleep(0.02)
        self.assertTrue(marker.exists())
        self.assertTrue(urlopen.call_args[0][0].full_url.endswith("/record/stop"))
        self.assertEqual(c.att.calls[-2:], ["off", "close"])
        self.assertIsNone(p.c)

    def test_poweroff_refused_while_belt_pick_runs(self):
        c = FakeController()
        p, states = self.panel(c, poweroff=("touch", "/nonexistent/should-not-run"))
        with mock.patch.object(p, "running", return_value=True), \
                mock.patch.object(robot_panel.subprocess, "run") as run:
            p.submit({"cmd": "poweroff"})
            s = wait_for(states, lambda s: "turning off" in s["msg"])
        run.assert_not_called()
        self.assertIn("STOP", s["msg"])
        self.assertIs(p.c, c)

    def test_jog_feed_and_accel_then_m502_on_release(self):
        c = FakeController()
        p, states = self.panel(c)
        p.submit({"cmd": "jog", "axis": "z", "dir": -1})
        wait_for(states, lambda s: s["pos"] == [0.0, 0.0, -810.0])
        self.assertEqual(c.sent, [f"G01 X0.0 Y0.0 Z-810.0 F{robot_panel.JOG_FEED} A{robot_panel.JOG_ACCEL}"])
        self.assertTrue(p._release())
        self.assertEqual(c.sent[-1], "M502")
        self.assertEqual(c.att.calls[-2:], ["off", "close"])   # valve off, then the GPIO line let go for belt_pick
        self.assertFalse(p.accel_changed)

    def test_m502_init_success_counts_as_done(self):
        c = FakeController(m502_ok="init")
        p, _ = self.panel(c)
        p.accel_changed = True
        self.assertTrue(p._release())
        self.assertFalse(p.accel_changed)

    def test_no_m502_without_jogs(self):
        c = FakeController()
        p, _ = self.panel(c)
        self.assertTrue(p._release())
        self.assertEqual(c.sent, [])

    def test_start_refused_when_m502_fails(self):
        c = FakeController(m502_ok=False)
        p, states = self.panel(c)
        p.accel_changed = True
        with mock.patch.object(robot_panel.subprocess, "Popen") as popen:
            p.submit({"cmd": "start", "swapped": False, "belt": 50})
            s = wait_for(states, lambda s: "M502" in s["msg"])
        popen.assert_not_called()
        self.assertIn("power-cycle", s["msg"])

    def test_gripper_buttons(self):
        c = FakeController()
        p, states = self.panel(c)
        p.submit({"cmd": "grip", "close": True})
        wait_for(states, lambda s: s["msg"] == "Gripper closed")
        p.submit({"cmd": "grip", "close": False})
        wait_for(states, lambda s: s["msg"] == "Gripper open")
        self.assertEqual(c.att.calls, ["grab", "release"])


class LockTest(unittest.TestCase):
    def test_jog_needs_home(self):
        states = []
        p = robot_panel.Panel(states.append)
        p.submit({"cmd": "jog", "axis": "x", "dir": 1})
        end = time.time() + 2
        while time.time() < end and not states:
            time.sleep(0.02)
        self.assertEqual(states[-1]["msg"], "Home the robot first")

    def test_cancel_drops_queued_and_taps_dont_pile_up(self):
        block, started = threading.Event(), threading.Event()

        def slow_home(self, cmd):
            started.set()
            block.wait(5)

        with mock.patch.object(robot_panel.Panel, "_home", slow_home):
            p = robot_panel.Panel(lambda s: None)
            p.submit({"cmd": "home"})
            self.assertTrue(started.wait(2))
            for _ in range(5):
                p.submit({"cmd": "jog", "axis": "x", "dir": 1})
            self.assertEqual(p.jobs.qsize(), 2)   # at most 2 jogs wait
            self.assertEqual(p.cancel(), 2)
            self.assertEqual(p.jobs.qsize(), 0)
            block.set()



class ReconnectTest(unittest.TestCase):
    def test_home_reconnects_after_usb_disconnect(self):
        states = []
        p = robot_panel.Panel(states.append)
        connects = []
        alive = [True]

        class FakeRobot:
            is_open = True
            port = None
            def close(self): self.is_open = False

        class FakeCtrl:
            def __init__(self, idx):
                self.idx = idx
                self.robot = FakeRobot()
                self.att = mock.MagicMock(ser=None)
                self.conv = mock.MagicMock(ser=None)
                self.pos = None
                self.at_home = False
            def reference(self):
                if not alive[0]:
                    raise OSError("robot USB serial port disconnected")
                self.pos = ctl.HOME_POS
                self.at_home = True

        def fake_connect():
            c = FakeCtrl(len(connects) + 1)
            connects.append(c)
            p.c = c
            alive[0] = True

        with mock.patch.object(p, "_connect", side_effect=fake_connect),                 mock.patch.object(robot_panel.ctl, "serial_alive", side_effect=lambda ser: alive[0]):
            p._home({"cmd": "home"})
            self.assertEqual(len(connects), 1)
            # Simulate USB reset (port deleted) between two Homes
            alive[0] = False
            p._home({"cmd": "home"})
            self.assertEqual(len(connects), 2)
            self.assertEqual(states[-1]["msg"], "Homed")


class BeltOverrideTest(unittest.TestCase):
    def _make_cal(self, path, z=-832.0):
        cal = robot_panel.rc.RobotCal(
            860.8, [87.0, -133.0],
            [(0.0, z), (110.1, z), (220.2, z)],
            touches=[
                {"name": "outer edge", "robot": [0.0, 87.0, z]},
                {"name": "inner edge", "robot": [0.0, -133.0, z]},
                {"name": "middle", "robot": [0.0, -23.0, z]},
            ],
        )
        cal.save(path)
        return cal

    def test_belt_override_allows_jog_below_floor_and_custom_step(self):
        c = FakeController()
        c.pos = (0.0, 0.0, -827.0)
        states = []
        p = robot_panel.Panel(states.append)
        p.c, p.floor_z, p.belt_z = c, -827.0, -832.0
        with mock.patch.object(robot_panel.robot_stop, "find_runs", return_value=[]):
            # Normal jog refused at -827
            p.submit({"cmd": "jog", "axis": "z", "dir": -1})
            s = wait_for(states, lambda s: "lowest jog" in s["msg"])
            self.assertIn("-827", s["msg"])
            # Enable override: can jog down 10 mm and 1 mm
            p.submit({"cmd": "belt_override", "enabled": True})
            wait_for(states, lambda s: s["belt_override"] is True)
            p.submit({"cmd": "jog", "axis": "z", "dir": -1, "step": 10})
            wait_for(states, lambda s: s["pos"] == [0.0, 0.0, -837.0])
            p.submit({"cmd": "jog", "axis": "z", "dir": -1, "step": 1})
            wait_for(states, lambda s: s["pos"] == [0.0, 0.0, -838.0])
            # Still refuses below ctl.Z_MIN
            c.pos = (0.0, 0.0, ctl.Z_MIN)
            p.submit({"cmd": "jog", "axis": "z", "dir": -1, "step": 1})
            s = wait_for(states, lambda s: "lowest allowed" in s["msg"])
            self.assertIn(str(int(ctl.Z_MIN)), s["msg"])
            # Cancel override restores floor
            p.submit({"cmd": "belt_override", "enabled": False})
            wait_for(states, lambda s: s["belt_override"] is False)
            c.pos = (0.0, 0.0, -827.0)
            p.submit({"cmd": "jog", "axis": "z", "dir": -1})
            wait_for(states, lambda s: "lowest jog" in s["msg"])

    def test_set_belt_updates_cal_lifts_and_restores_limit(self):
        with tempfile.TemporaryDirectory() as d:
            cal_path = Path(d) / "robot_cal.json"
            self._make_cal(cal_path, z=-832.0)
            with mock.patch.object(robot_panel.rc, "CAL_FILE", cal_path),                     mock.patch.object(robot_panel.robot_stop, "find_runs", return_value=[]):
                c = FakeController()
                c.pos = (0.0, -23.0, -862.0)
                states = []
                p = robot_panel.Panel(states.append)
                p.c = c
                # Refused without override
                p.submit({"cmd": "set_belt"})
                wait_for(states, lambda s: "Override belt limit" in s["msg"])
                # Enable override, save new belt height at Z -862
                p.submit({"cmd": "belt_override", "enabled": True})
                wait_for(states, lambda s: s["belt_override"] is True)
                p.submit({"cmd": "set_belt"})
                s = wait_for(states, lambda s: "Belt saved at Z -862.0" in s["msg"])
                self.assertFalse(s["belt_override"])
                self.assertEqual(s["belt_z"], -862.0)
                self.assertEqual(s["floor_z"], -857.0)
                self.assertEqual(s["pos"], [0.0, -23.0, -857.0])
                # Saved file has shifted z_profile and touches
                saved = robot_panel.rc.RobotCal.load(cal_path)
                self.assertEqual([z for _, z in saved.z_profile], [-862.0, -862.0, -862.0])
                self.assertEqual([t["robot"][2] for t in saved.touches], [-862.0, -862.0, -862.0])
                # New floor is immediately enforced on subsequent jog down
                p.submit({"cmd": "jog", "axis": "z", "dir": -1, "step": 1})
                s = wait_for(states, lambda s: "lowest jog is Z -857" in s["msg"])
                self.assertIn("-857", s["msg"])


class CoordCheckTest(unittest.TestCase):
    def test_coord_check_posts_pose_on_toggle_and_jog(self):
        c = FakeController()
        c.pos = (0.0, -23.0, -850.0)
        states, posted = [], []
        p = robot_panel.Panel(states.append)
        p.c, p.floor_z = c, -910.0
        done_ev = threading.Event()

        def fake_post(payload):
            posted.append(payload)
            done_ev.set()

        with mock.patch.object(p, "_post_pose", side_effect=fake_post):
            # Jog while coord_check is off does not post anything
            p.submit({"cmd": "jog", "axis": "x", "dir": 1})
            wait_for(states, lambda s: s["pos"] == [10.0, -23.0, -850.0])
            self.assertEqual(posted, [])

            # Turn coord_check on -> posts active=True with current pos
            done_ev.clear()
            p.submit({"cmd": "coord_check", "enabled": True})
            wait_for(states, lambda s: s["coord_check"] is True)
            self.assertTrue(done_ev.wait(2))
            self.assertTrue(posted[-1]["active"])
            self.assertEqual(posted[-1]["pos"], [10.0, -23.0, -850.0])

            # Jog Y- -> posts from_pos, target pos, axis="y", dir=-1
            done_ev.clear()
            p.submit({"cmd": "jog", "axis": "y", "dir": -1, "step": 10})
            wait_for(states, lambda s: s["pos"] == [10.0, -33.0, -850.0])
            self.assertTrue(done_ev.wait(2))
            self.assertEqual(posted[-1]["axis"], "y")
            self.assertEqual(posted[-1]["dir"], -1)
            self.assertEqual(posted[-1]["from_pos"], [10.0, -23.0, -850.0])
            self.assertEqual(posted[-1]["pos"], [10.0, -33.0, -850.0])

            # Turn coord_check off -> posts clear
            done_ev.clear()
            p.submit({"cmd": "coord_check", "enabled": False})
            wait_for(states, lambda s: s["coord_check"] is False)
            self.assertTrue(done_ev.wait(2))
            self.assertFalse(posted[-1]["active"])


if __name__ == "__main__":
    unittest.main()


