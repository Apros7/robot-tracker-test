"""Tests for planner.py and prioritize.py. No robot, belt or tracker needed.

    cd prioritization && python3 -m unittest test_planner.py
"""

import math
import unittest

import numpy as np

import planner
import prioritize
from planner import Frame, Motion, Sequence, plan_pick

PICK_LINE = 671.4
EDGE_Y = -110.5  # belt y = 0 edge in robot Y, belt runs +Y from it (robot centred on the 221 mm belt)


def frame():
    return Frame.from_belt_pick(PICK_LINE, EDGE_Y, 1.0)


def brute_earliest(fr, m, seq, x, y, speed, start, free, step=0.001):
    """Reference: scan every millisecond."""
    d, follow = fr.travel() * speed, seq.follow_s()
    for k in range(int(30 / step)):
        t = k * step
        p = fr.to_robot(x + speed * t, y)
        e = p + d * follow
        if m.inside(*p) and m.inside(*e) and free + m.move_s(np.hypot(*(p - start))) <= t:
            return t
    return None


class FrameTest(unittest.TestCase):
    def test_belt_pick_model(self):
        fr = frame()
        np.testing.assert_allclose(fr.to_robot(PICK_LINE, 0), [0, EDGE_Y])
        np.testing.assert_allclose(fr.to_robot(PICK_LINE + 100, 50), [-100, EDGE_Y + 50])
        np.testing.assert_allclose(fr.to_belt(*fr.to_robot(321, 87)), [321, 87])

    def test_fit_recovers_twist_and_offset(self):
        th = math.radians(2)
        R = np.array([[math.cos(th), -math.sin(th)], [math.sin(th), math.cos(th)]])
        true = Frame(R @ frame().A, R @ frame().b + [3, -4])
        belt = [(450, 20), (900, 20), (450, 200), (900, 200), (670, 110)]
        fitted = Frame.fit(belt, [true.to_robot(*b) for b in belt])
        self.assertLess(fitted.residuals(belt, [true.to_robot(*b) for b in belt]).max(), 1e-6)


class RobotCalTest(unittest.TestCase):
    """The planner must work with the root's RobotCal, which the ported code will use."""

    def setUp(self):
        import sys
        from pathlib import Path
        root = str(Path(__file__).resolve().parent.parent)
        if root not in sys.path:
            sys.path.append(root)  # read-only import of ../robot_calibration.py
        try:
            import robot_calibration
        except ImportError:
            self.skipTest("no ../robot_calibration.py")
        fr = frame()
        self.cal = robot_calibration.RobotCal(fr.A, fr.b, {"z0": -780, "dzdx": 0, "dzdy": 0, "x0": 0, "y0": 0})

    def test_same_frame_and_same_plan(self):
        fr = Frame.from_robot_cal(self.cal)
        np.testing.assert_allclose(fr.to_robot(321, 87), self.cal.to_robot(321, 87))
        np.testing.assert_allclose(Frame.from_robot_cal(self.cal.to_dict()).b, self.cal.offset)
        a = plan_pick(self.cal, Motion(), Sequence(), 200, 60, 300, (250, -90))
        b = plan_pick(frame(), Motion(), Sequence(), 200, 60, 300, (250, -90))
        self.assertTrue(a.ok)
        self.assertAlmostEqual(a.t_down, b.t_down)


class MotionTest(unittest.TestCase):
    def test_trapezoid(self):
        m = Motion(v_max=1000, accel=10000, per_cmd_s=0)
        self.assertAlmostEqual(m.move_s(50), 2 * math.sqrt(50 / 10000))     # triangle
        self.assertAlmostEqual(m.move_s(500), 500 / 1000 + 1000 / 10000)  # trapezoid

    def test_measured_reach_interpolates_and_is_capped(self):
        m = Motion(radius=290, reach_polar=[(0, 250), (90, 200), (180, 350), (270, 260)])
        self.assertAlmostEqual(m.reach_at(45), 225)
        self.assertAlmostEqual(m.reach_at(180), 290)          # measured 350, software limit 290
        self.assertAlmostEqual(m.reach_at(315), 255)          # wraps round 360
        self.assertTrue(m.inside(240, 0))
        self.assertFalse(m.inside(0, 210))

    def test_fit_motion(self):
        true = Motion(v_max=900, accel=7000, per_cmd_s=0.03)
        samples = [(d, true.move_s(d)) for d in (10, 25, 50, 100, 200, 300)]
        accel, per_cmd = planner.fit_motion(samples, 900)
        self.assertAlmostEqual(accel, 7000, delta=150)
        self.assertAlmostEqual(per_cmd, 0.03, delta=0.002)


class PlanPickTest(unittest.TestCase):
    def setUp(self):
        self.fr, self.m, self.seq = frame(), Motion(), Sequence()

    def test_matches_millisecond_scan(self):
        for x, y, start, free in [(200, 60, (250, -90), 0), (200, 0, (0, 150), 0.6), (500, 200, (-200, 0), 0.2),
                                  (-100, 110, (0, -90), 1.5)]:
            p = plan_pick(self.fr, self.m, self.seq, x, y, 300, start, free)
            ref = brute_earliest(self.fr, self.m, self.seq, x, y, 300, np.array(start, float), free)
            self.assertEqual(p.ok, ref is not None, (x, y))
            if p.ok:
                self.assertAlmostEqual(p.t_down, ref, delta=0.002)
                self.assertTrue(self.m.inside(*p.xy_down) and self.m.inside(*p.xy_closed))
                self.assertGreaterEqual(p.slack_s, -1e-6)
                self.assertGreater(p.t_free, p.t_lifted)

    def test_off_belt_y_is_outside_the_reach(self):
        p = plan_pick(self.fr, self.m, self.seq, 200, 600, 300, (0, 0))  # robot Y ~ 400: past r = 290
        self.assertFalse(p.ok)
        self.assertIn("outside", p.reason)

    def test_busy_robot_is_too_late(self):
        p = plan_pick(self.fr, self.m, self.seq, 600, 0, 300, (0, 150), free_in_s=1.5)
        self.assertFalse(p.ok)

    def test_object_already_past_the_reach(self):
        self.assertFalse(plan_pick(self.fr, self.m, self.seq, 1200, 110, 300, (0, -90)).ok)


class ChooseTest(unittest.TestCase):
    def setUp(self):
        self.fr, self.m, self.seq = frame(), Motion(), Sequence()

    def test_targets_from_pick(self):
        data = {"speed_mm_s": 300, "pick_line_mm": PICK_LINE,
                "picks": [{"id": 1, "t_pick": 102.0, "y_mm": 40}, {"id": 2, "t_pick": 101.0, "y_mm": 90}]}
        targets, speed = prioritize.targets_from_pick(data, 100.0, skip={2})
        self.assertEqual(speed, 300)
        self.assertEqual([t.id for t in targets], [1])
        self.assertAlmostEqual(targets[0].x_mm, PICK_LINE - 600)

    def test_nothing_to_pick_means_wait(self):
        self.assertIsNone(prioritize.choose([], 300, self.fr, self.m, self.seq, (0, -90)))
        far = [prioritize.Target(1, 300, 600, {})]  # off the belt, outside the reach
        self.assertIsNone(prioritize.choose(far, 300, self.fr, self.m, self.seq, (0, -90)))

    def test_order_picks_as_many_as_possible(self):
        fast = Sequence(hover_mm=10, descend_s=0.08, close_s=0.15, close_extra_s=0, lift_mm=15, release_s=0.08,
                        drop_xy=(0.0, 140.0), drop_above_mm=15)
        targets = [prioritize.Target(i, x, y, {}) for i, (x, y) in enumerate([(100, 30), (-150, 180), (-450, 100)])]
        c = prioritize.choose(targets, 300, self.fr, self.m, fast, (250, -90))
        self.assertEqual(c.picks, 3)
        self.assertEqual(sorted(c.order), [0, 1, 2])
        # The chosen first pick really is feasible from where the robot is.
        self.assertTrue(plan_pick(self.fr, self.m, fast, targets[c.order[0]].x_mm, targets[c.order[0]].y_mm,
                                  300, (250, -90)).ok)

    def test_slow_sequence_cannot_pick_all(self):
        targets = [prioritize.Target(i, x, 110, {}) for i, x in enumerate([200, 100, 0])]  # 100 mm apart
        c = prioritize.choose(targets, 300, self.fr, self.m, self.seq, (250, -90))
        self.assertLess(c.picks, 3)


if __name__ == "__main__":
    unittest.main()
