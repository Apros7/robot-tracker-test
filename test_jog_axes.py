import unittest
from unittest import mock

import belt_pick as bp


class FakeController:
    def __init__(self):
        self.sent = []
        self.pos = None
    def robot_cmd(self, cmd, timeout=30, done=()):
        self.sent.append(cmd)
        return True, []


class JogAxesTest(unittest.TestCase):
    def test_z_stops_at_z_min(self):
        c = FakeController()
        keys = iter(["-"] * 8 + ["+", "\n"])
        with mock.patch.object(bp, "read_key", lambda: next(keys)), mock.patch("builtins.print"):
            q = bp.jog_axes(c, {"x": 0.0, "y": 30.0, "z": -826.0, "w": 0.0}, "z", z_min=-896.0)
        self.assertEqual(q["z"], -886.0)   # down to -896 (7 steps), the 8th refused, then up 10
        self.assertEqual(len(c.sent), 8)
        self.assertIn("Z-896.00", c.sent[-2])


if __name__ == "__main__":
    unittest.main()
