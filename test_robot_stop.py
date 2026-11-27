import os
import signal
import tempfile
import unittest
from pathlib import Path

import robot_stop


def fake_proc(root, pid, argv, start=100, sigign="0000000000000000"):
    d = Path(root) / str(pid)
    d.mkdir()
    (d / "cmdline").write_bytes(b"\0".join(a.encode() for a in argv) + b"\0")
    fields = ["S"] + ["0"] * 18 + [str(start)] + ["0"] * 5   # field 22 = start time
    (d / "stat").write_text(f"{pid} (python3) " + " ".join(fields))
    (d / "status").write_text(f"Name:\tpython3\nSigIgn:\t{sigign}\n")


class StopTest(unittest.TestCase):
    def setUp(self):
        robot_stop._signalled.clear()
        self.tmp = tempfile.TemporaryDirectory()
        self.proc = Path(self.tmp.name)
        (self.proc / "self").mkdir()   # non-numeric entries are skipped

    def tearDown(self):
        self.tmp.cleanup()

    def test_finds_python_runs_only(self):
        fake_proc(self.proc, 10, ["python3", "-u", "belt_pick.py"])
        fake_proc(self.proc, 11, ["/usr/bin/python3", "/home/x/belt_follow.py", "--calibrate"])
        fake_proc(self.proc, 12, ["/bin/bash", "-c", "python3 belt_pick.py"])   # the shell, not the run
        fake_proc(self.proc, 13, ["python3", "live.py"])
        runs = sorted(robot_stop.find_runs(self.proc), key=lambda r: r["pid"])
        self.assertEqual([(r["pid"], r["script"]) for r in runs], [(10, "belt_pick.py"), (11, "belt_follow.py")])

    def test_sigint_once_per_run(self):
        fake_proc(self.proc, 10, ["python3", "belt_pick.py"])
        sent = []
        kill = lambda pid, sig: sent.append((pid, sig))
        self.assertEqual(robot_stop.stop(self.proc, kill), "Stopping belt_pick.py")
        self.assertEqual(robot_stop.stop(self.proc, kill), "belt_pick.py already stopping")
        self.assertEqual(sent, [(10, signal.SIGINT)])

    def test_reused_pid_is_a_new_run(self):
        fake_proc(self.proc, 10, ["python3", "belt_pick.py"], start=100)
        sent = []
        robot_stop.stop(self.proc, lambda pid, sig: sent.append(pid))
        (self.proc / "10" / "stat").write_text("10 (python3) " + " ".join(["S"] + ["0"] * 18 + ["200"] + ["0"] * 5))
        robot_stop.stop(self.proc, lambda pid, sig: sent.append(pid))
        self.assertEqual(sent, [10, 10])

    def test_ignored_sigint_reported_not_sent(self):
        fake_proc(self.proc, 10, ["python3", "belt_pick.py"], sigign="0000000000000002")   # bit 1 = SIGINT
        sent = []
        msg = robot_stop.stop(self.proc, lambda pid, sig: sent.append(pid))
        self.assertIn("NOT stopped", msg)
        self.assertEqual(sent, [])

    def test_nothing_running(self):
        self.assertEqual(robot_stop.stop(self.proc, lambda pid, sig: None), "Nothing running")

    def test_other_users_ignored(self):
        fake_proc(self.proc, 10, ["python3", "belt_pick.py"])
        self.assertEqual(robot_stop.find_runs(self.proc, uid=os.getuid() + 1), [])


if __name__ == "__main__":
    unittest.main()
