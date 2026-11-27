"""belt.py: the belt is always sent b0 and the stop counts only when the Uno answers belt=0."""
import os
import signal
import sys
import threading
import time
import types
import unittest

# belt imports pyserial; the tests run without it
for name in ("serial", "serial.tools", "serial.tools.list_ports"):
    sys.modules.setdefault(name, types.ModuleType(name))
sys.modules["serial"].SerialException = getattr(sys.modules["serial"], "SerialException", OSError)
import belt  # noqa: E402


class FakeUno:
    """Answers bN with belt=N like firmware/belt_valve, unless `deaf` (no answers)."""

    def __init__(self, deaf=False, noise=""):
        self.deaf, self.out, self.sent = deaf, noise.encode(), []

    def write(self, data):
        self.sent.append(data.decode())
        if not self.deaf and data.startswith(b"b"):
            self.out += f"belt={int(data[1:])}\n".encode()

    def flush(self):
        pass

    @property
    def in_waiting(self):
        return len(self.out)

    def read(self, n):
        if not self.out:
            time.sleep(0.01)
        data, self.out = self.out[:n], self.out[n:]
        return data


class BeltTest(unittest.TestCase):
    def setUp(self):
        self.handlers = {s: signal.getsignal(s) for s in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP)}
        for s in self.handlers:
            signal.signal(s, belt._raise_stop)

    def tearDown(self):
        for s, h in self.handlers.items():
            signal.signal(s, h)

    def test_confirms_and_skips_other_lines(self):
        uno = FakeUno(noise="valve=0\n")
        self.assertTrue(belt.set_belt(uno, 65))

    def test_time_limit_stops(self):
        uno = FakeUno()
        self.assertTrue(belt.run(uno, 65, seconds=0.3))
        self.assertEqual(uno.sent, ["b65\n", "b0\n"])

    def test_sigterm_stops(self):
        uno = FakeUno()
        threading.Timer(0.3, os.kill, (os.getpid(), signal.SIGTERM)).start()
        self.assertTrue(belt.run(uno, 65))
        self.assertEqual(uno.sent[-1], "b0\n")

    def test_error_while_running_still_stops(self):
        uno = FakeUno()

        def broken(_):
            raise OSError("camera gone")

        with self.assertRaises(OSError):
            belt.run(uno, 65, sleep=broken)
        self.assertEqual(uno.sent[-1], "b0\n")

    def test_unconfirmed_stop_is_retried_and_reported(self):
        uno = FakeUno(deaf=True)
        belt.REPLY_S, old = 0.05, belt.REPLY_S
        try:
            self.assertFalse(belt.run(uno, 0))
        finally:
            belt.REPLY_S = old
        self.assertEqual(uno.sent, ["b0\n"] * belt.STOP_TRIES)


if __name__ == "__main__":
    unittest.main()
