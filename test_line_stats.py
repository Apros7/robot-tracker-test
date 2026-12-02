import json
import tempfile
import time
import unittest
from pathlib import Path

import line_stats

# Lines as belt_pick.py prints them (belt_pick_screen.log, 2026-11-26)
RUN = """Waiting for cutlery. Ctrl-C stops.
id 30: y 118 mm, grip 11 mm wide, conf 0.98 over 3 detections, angle 50 -> W50, belt 175 mm/s, pick line in 2.69 s
  to hover over belt x 454: estimated 0.11 s, took 0.07 s
  started +0.00 s from the midpoint's arrival, closed following belt x 491 -> 535
  to drop-off X0 Y200 Z-730 took 0.25 s, opening 0.18 s after the start
id 31: past or outside the reach, skipped
id 32: y 101 mm, grip 21 mm wide, conf 0.98 over 3 detections, angle 50 -> W50, belt 214 mm/s, pick line in 1.86 s
  past the reach, skipped
id 33: no grip point (no section fits between the fingers), skipped
id 34: y 151 mm, grip 15 mm wide, conf 0.98 over 3 detections, angle -50 -> W-50, belt 204 mm/s, pick line in 1.94 s
  to drop-off X0 Y200 Z-730 took 0.25 s, opening 0.18 s after the start
""".splitlines()


class Clock:
    def __init__(self, t):
        self.t = t

    def __call__(self):
        return self.t


class LineStatsTest(unittest.TestCase):
    def setUp(self):
        self.path = Path(tempfile.mkdtemp()) / "stats.json"
        self.clock = Clock(time.mktime((2026, 11, 26, 12, 0, 0, 0, 0, -1)))
        self.s = line_stats.LineStats(self.path, self.clock)

    def test_counts_picks_and_skips(self):
        self.s.start_run()
        for line in RUN:
            self.clock.t += 1
            self.s.line(line)
        snap = self.s.snapshot()
        self.assertEqual((snap["run"]["picks"], snap["run"]["skipped"]), (2, 3))
        self.assertEqual((snap["today"]["picks"], snap["today"]["skipped"]), (2, 3))

    def test_lines_outside_a_run_are_ignored(self):
        for line in RUN:
            self.s.line(line)
        self.assertEqual(self.s.snapshot()["today"]["picks"], 0)

    def test_objects_count_only_while_sorting_and_survive_a_live_restart(self):
        self.s.objects(40)            # idle: only the baseline
        self.s.start_run()
        self.s.objects(45)
        self.s.objects(3)             # live.py restarted: counts from 0 again
        self.s.end_run(0)
        self.s.objects(60)            # after the run: not counted
        snap = self.s.snapshot()
        self.assertEqual((snap["run"]["objects"], snap["today"]["objects"]), (8, 8))

    def test_share_and_rate(self):
        self.s.start_run()
        self.s.objects(0)
        self.s.objects(10)
        for line in RUN:
            self.clock.t += 10
            self.s.line(line)
        run = self.s.snapshot()["run"]
        self.assertEqual(run["share"], 20)
        self.assertEqual(run["rate_per_min"], round(2 * 60 / run["elapsed_s"], 1))

    def test_day_totals_kept_on_disk_and_reset_at_midnight(self):
        self.s.start_run()
        for line in RUN:
            self.s.line(line)
        self.s.end_run(0)
        again = line_stats.LineStats(self.path, self.clock)
        self.assertEqual(again.snapshot()["today"]["picks"], 2)
        self.clock.t += 86400
        self.assertEqual(again.snapshot()["today"]["picks"], 0)
        self.assertEqual(json.loads(self.path.read_text())["days"]["2026-11-27"]["picks"], 0)

    def run_day(self, picks, objects):
        self.s.start_run()
        self.s.objects(0)
        self.s.objects(objects)
        for line in ["  to drop-off X0 Y200 Z-730"] * picks:
            self.s.line(line)
        self.s.end_run(0)
        self.s.last_objects = None

    def test_week_and_month_sum_the_days(self):
        # 2026-11-26 is a Thursday: 30 Nov (Monday) starts a new week, 1 Dec a new month
        self.run_day(2, 10)               # Thu 26 Nov
        self.clock.t += 86400
        self.run_day(3, 10)               # Fri 27 Nov
        p = self.s.snapshot()["periods"]
        self.assertEqual((p["today"]["picks"], p["week"]["picks"], p["month"]["picks"]), (3, 5, 5))
        self.assertEqual((p["today"]["share"], p["week"]["share"]), (30, 25))
        self.clock.t += 3 * 86400         # Mon 30 Nov
        self.run_day(1, 4)
        p = self.s.snapshot()["periods"]
        self.assertEqual((p["today"]["picks"], p["week"]["picks"], p["month"]["picks"]), (1, 1, 6))
        self.clock.t += 86400             # Tue 1 Dec
        p = line_stats.LineStats(self.path, self.clock).snapshot()["periods"]
        self.assertEqual((p["today"]["picks"], p["week"]["picks"], p["month"]["picks"]), (0, 1, 0))
        self.assertIsNone(p["month"]["share"])

    def test_reads_the_old_one_day_file(self):
        self.path.write_text(json.dumps({"date": "2026-11-26", "picks": 4, "skipped": 1, "objects": 8,
                                         "runs": 1, "sorting_s": 60.0}))
        p = line_stats.LineStats(self.path, self.clock).snapshot()["periods"]
        self.assertEqual((p["today"]["picks"], p["today"]["share"]), (4, 50))


if __name__ == "__main__":
    unittest.main()
