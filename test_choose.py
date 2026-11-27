import time
import unittest
from unittest import mock

import belt_pick as bp
from test_robot_calibration import flat_cal, recording_picker


def picks(*entries, speed=150.0):
    return {"speed_mm_s": speed, "pick_line_mm": 500.0, "picks": list(entries)}


class ChooseIdleTest(unittest.TestCase):
    def setUp(self):
        self.p = recording_picker(bp, flat_cal(), pos=(0.0, 0.0, -780.0))

    def choose(self, data, done=None):
        with mock.patch.object(bp, "fetch", lambda: data), mock.patch("builtins.print") as out:
            result = self.p.choose(set() if done is None else done)
        return result, " ".join(str(c.args[0]) for c in out.call_args_list)

    def test_empty_belt_is_not_a_reason(self):
        (pick, _, _), _ = self.choose(picks())
        self.assertIsNone(pick)
        self.assertIsNone(self.p.idle)
        self.choose({"speed_mm_s": None, "pick_line_mm": 500.0, "picks": []})
        self.assertIsNone(self.p.idle)

    def test_tracker_down(self):
        self.choose(None)
        self.assertIn("doesn't answer", self.p.idle)

    def test_no_speed_with_objects(self):
        self.choose({"speed_mm_s": None, "pick_line_mm": 500.0, "picks": [{"id": 1, "y_mm": 100, "t_pick": time.time()}]})
        self.assertIn("no belt speed", self.p.idle)

    def test_pending_grip_waits_then_is_skipped_past_the_reach(self):
        coming = {"id": 3, "y_mm": 100.0, "t_pick": time.time() + 2, "grip_status": "pending"}
        self.choose(picks(coming))
        self.assertIn("id 3: waiting for its grip point", self.p.idle)
        gone = dict(coming, t_pick=time.time() - 10)   # 1500 mm past the line
        done = set()
        _, printed = self.choose(picks(gone), done)
        self.assertIn("still not worked out", printed)
        self.assertIn(3, done)


if __name__ == "__main__":
    unittest.main()
