import math
import sys
import tempfile
import types
import unittest
from pathlib import Path

import numpy as np

import robot_calibration as rc

W = rc.BELT_WIDTH_MM


def touches(y0=110.0, y1=-103.1, z0=-835.0, zm=-836.0, z1=-834.0):
    """outer, inner, middle like the rig: y = 0 edge at robot Y 110, far edge at -103."""
    return [0.0, y0, z0], [0.0, y1, z1], [0.0, (y0 + y1) / 2, zm]


class CalibrateTest(unittest.TestCase):
    def setUp(self):
        outer, inner, middle = touches()
        self.cal = rc.calibrate(150.0, 500.0, outer, inner, middle, [0.0, 200.0, -760.0], "abc", (-1.0, 3.0))

    def test_pick_line_is_the_measured_spot_plus_the_distance(self):
        self.assertEqual(self.cal.line_mm, 650.0)
        np.testing.assert_allclose(self.cal.to_robot(650.0, 0.0), [0.0, 110.0])
        np.testing.assert_allclose(self.cal.to_robot(650.0, W), [0.0, -103.1])

    def test_downstream_is_robot_minus_x_at_the_along_scale(self):
        x, _ = self.cal.to_robot(750.0, 50.0)
        self.assertAlmostEqual(x, -100.0 * rc.ALONG_SCALE)
        np.testing.assert_allclose(self.cal.to_belt(*self.cal.to_robot(712.0, 33.0)), [712.0, 33.0], atol=1e-9)

    def test_edges_either_way_round_give_the_same_y(self):
        outer, inner, middle = touches()
        swapped = rc.calibrate(150.0, 500.0, inner, outer, middle, None)
        np.testing.assert_allclose(swapped.to_robot(650.0, 40.0), self.cal.to_robot(650.0, 40.0))
        self.assertEqual(self.cal.report["y0_edge"], "outer")
        self.assertEqual(swapped.report["y0_edge"], "inner")
        self.assertEqual([n for n, _ in swapped.edges()], ["outer edge", "inner edge"])

    def test_positive_downstream_x_and_across_y_round_trip(self):
        outer, inner, middle = touches()
        cal = rc.calibrate(150.0, 500.0, outer, inner, middle, [0.0, 200.0, -760.0],
                           downstream_x=1.0, across_y=1.0)
        self.assertEqual(cal.downstream_x, 1.0)
        # +x along belt -> +X robot; +y across belt -> +Y robot (y=0 is smaller Y)
        x, _ = cal.to_robot(750.0, 50.0)
        self.assertAlmostEqual(x, 100.0 * rc.ALONG_SCALE)
        np.testing.assert_allclose(cal.to_robot(650.0, 0.0), [0.0, -103.1])
        np.testing.assert_allclose(cal.to_robot(650.0, W), [0.0, 110.0])
        np.testing.assert_allclose(cal.to_belt(*cal.to_robot(712.0, 33.0)), [712.0, 33.0], atol=1e-9)
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "cal.json"
            cal.save(p)
            loaded = rc.RobotCal.load(p)
            self.assertEqual(loaded.downstream_x, 1.0)
            np.testing.assert_allclose(loaded.to_robot(712.0, 33.0), cal.to_robot(712.0, 33.0))

    def test_height_goes_through_all_three_touches(self):
        for y, z in ((0.0, -835.0), (W / 2, -836.0), (W, -834.0)):
            self.assertAlmostEqual(self.cal.z_at(*self.cal.to_robot(650.0, y)), z, places=6)
            self.assertAlmostEqual(self.cal.z_at(*self.cal.to_robot(900.0, y)), z, places=6)   # flat along
        self.assertAlmostEqual(self.cal.z_at(0.0, 300.0), -835.0, places=6)   # off the belt: clamped to the edge
        self.assertAlmostEqual(self.cal.report["crown_mm"], -1.5)
        self.assertAlmostEqual(self.cal.report["z_across_mm"], 1.0)

    def test_report_and_w_kept(self):
        self.assertAlmostEqual(self.cal.report["across_scale"], 213.1 / W, places=4)
        self.assertAlmostEqual(self.cal.report["middle_y_mm"], W / 2)
        self.assertEqual((self.cal.w_sign, self.cal.w_offset), (-1.0, 3.0))
        self.assertEqual(self.cal.camera_cal_id, "abc")

    def test_finger_swap_moves_every_height(self):
        self.cal.shift_z(-4.0)
        self.assertEqual(self.cal.middle()[2], -840.0)
        self.assertEqual([p[2] for _, p in self.cal.edges()], [-839.0, -838.0])
        self.assertAlmostEqual(self.cal.z_at(*self.cal.to_robot(650.0, W / 2)), -840.0, places=6)
        self.assertAlmostEqual(self.cal.z_at(*self.cal.to_robot(650.0, 0.0)), -839.0, places=6)

    def test_bad_touches_are_refused(self):
        outer, inner, _ = touches()
        with self.assertRaises(ValueError):
            rc.calibrate(0.0, 0.0, outer, [0.0, 105.0, -835.0], outer, None)    # edges 5 mm apart
        with self.assertRaises(ValueError):
            rc.calibrate(0.0, 0.0, outer, inner, [0.0, 108.0, -835.0], None)    # middle on an edge

    def test_reach_is_where_the_belt_line_crosses_the_circle(self):
        x_in, x_out = self.cal.reach(0.0, 200.0)        # robot Y 110
        half = math.sqrt(200.0 ** 2 - 110.0 ** 2) / rc.ALONG_SCALE
        self.assertAlmostEqual(x_in, 650.0 - half)
        self.assertAlmostEqual(x_out, 650.0 + half)
        self.assertIsNone(self.cal.reach(0.0, 100.0))

    def test_save_and_load(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "robot_cal.json"
            self.cal.save(path)
            loaded = rc.RobotCal.load(path)
            path.write_text('{"rot": [[1, 0], [0, 1]], "offset": [0, 0]}')
            self.assertIsNone(rc.RobotCal.load(path))   # the old tape-measure format
        np.testing.assert_allclose(loaded.to_robot(1.0, 2.0), self.cal.to_robot(1.0, 2.0))
        self.assertAlmostEqual(loaded.z_at(0.0, 0.0), self.cal.z_at(0.0, 0.0))
        self.assertEqual(loaded.drop, [0.0, 200.0, -760.0])
        self.assertIsNone(rc.RobotCal.load(Path(d) / "missing.json"))


class WorkspaceTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # controller imports pyserial; the tests run without it
        for name in ("serial", "serial.tools", "serial.tools.list_ports"):
            sys.modules.setdefault(name, types.ModuleType(name))
        import controller
        cls.ctl = controller

    def test_radius_narrows_towards_the_top(self):
        ctl = self.ctl
        self.assertEqual(ctl.max_radius(-835.0), ctl.XY_MAX)
        self.assertLess(ctl.max_radius(ctl.SAFE_Z), ctl.max_radius(-800.0))
        self.assertEqual(ctl.max_radius(ctl.Z_MIN - 1), 0.0)
        self.assertEqual(ctl.max_radius(ctl.HOME_POS[2] + 1), 0.0)
        self.assertTrue(ctl.reachable(200.0, 110.0, -835.0))
        self.assertFalse(ctl.reachable(270.0, 110.0, ctl.SAFE_Z))   # the move the firmware refused
        self.assertFalse(ctl.reachable(0.0, 0.0, -700.0))            # above home, even at the centre

    def test_travel_height_stays_low_enough_for_both_ends(self):
        ctl = self.ctl
        self.assertEqual(ctl.travel_height((0.0, 0.0, -835.0), (10.0, 0.0, -835.0)), ctl.SAFE_Z)
        self.assertEqual(ctl.travel_height((0.0, 0.0, -840.0), (0.0, 0.0, -850.0)), -840.0)   # Z only: no lift
        z = ctl.travel_height((200.0, 110.0, -835.0), (-200.0, 110.0, -835.0))
        self.assertTrue(ctl.reachable(200.0, 110.0, z) and ctl.reachable(-200.0, 110.0, z))
        self.assertLess(z, ctl.SAFE_Z)
        self.assertGreater(z, -835.0)


class FingerStartTest(WorkspaceTest):
    def test_finger_swap_starts_at_800_unless_the_belt_is_higher(self):
        import belt_pick as bp
        self.assertEqual(bp.finger_start_z(-859.0), bp.FINGER_START_Z)
        self.assertEqual(bp.finger_start_z(-820.0), -820.0 + bp.FINGER_ABOVE_MM)


class RotationLimitTest(WorkspaceTest):
    def test_program_w_is_turned_from_neutral_and_limited(self):
        ctl = self.ctl
        self.assertEqual(ctl.robot_w(30.0), ctl.W_ZERO + 30.0)
        with self.assertRaises(ValueError):
            ctl.robot_w(ctl.W_RANGE + 1)
        self.assertTrue(ctl.raw_w_ok("G01 X0 Y0 Z-800"))
        self.assertTrue(ctl.raw_w_ok(f"G01 W{ctl.W_ZERO - ctl.W_RANGE:.0f}"))
        self.assertFalse(ctl.raw_w_ok(f"g01 w{ctl.W_ZERO + ctl.W_RANGE + 5:.0f} f200"))


class ReferenceTest(WorkspaceTest):
    def controller(self, att, refuse_g28=False):
        ctl = self.ctl
        c = ctl.Controller(None, att, None)
        c.sent = []

        def robot_cmd(cmd, timeout=30):
            c.sent.append(cmd)
            return (False, ["Unknown"]) if refuse_g28 and cmd == "G28" else (True, [])
        c.robot_cmd = robot_cmd
        return c

    def test_g28_then_home_then_gripper_to_neutral(self):
        ctl = self.ctl
        c = self.controller(ctl.ServoGripper.__new__(ctl.ServoGripper))
        c.reference()
        self.assertEqual(c.sent[0], "G28")
        self.assertEqual(c.sent[-1], f"G01 W{ctl.W_ZERO:.1f} F{ctl.FEED}")
        self.assertEqual(c.pos, ctl.HOME_POS)

    def test_no_turn_without_a_gripper(self):
        ctl = self.ctl
        c = self.controller(ctl.SuctionCup.__new__(ctl.SuctionCup))
        c.reference()
        self.assertEqual(c.sent[0], "G28")
        self.assertFalse(any("W" in cmd for cmd in c.sent))

    def test_refused_g28_stops(self):
        ctl = self.ctl
        c = self.controller(ctl.StepperGripper.__new__(ctl.StepperGripper), refuse_g28=True)
        with self.assertRaises(SystemExit):
            c.reference()
        self.assertEqual(c.sent, ["G28"])


class PneumaticGripperTest(WorkspaceTest):
    class FakeValve:
        """Stands in for valve_gpio.Valve (the Jetson's pin 29)."""
        def __init__(self):
            self.sent, self.closed = [], False
        def set(self, on):
            self.sent.append(bool(on))
        def close(self):
            self.closed = True

    def gripper(self):
        g = self.ctl.PneumaticGripper()
        g.valve = self.FakeValve()
        g.CLOSE_S = g.OPEN_S = 0.0
        return g

    def test_valve_commands_and_rounding(self):
        g = self.gripper()
        self.assertIsInstance(g, self.ctl.FingerGripper)   # W turns, start check, pre-close all apply
        g.grab()
        self.assertTrue(g.is_active)
        g.close_to(0.3)    # belt_pick's PRECLOSE: open
        g.close_to(0.9)    # JOG_CLOSE: closed
        g.off()
        self.assertEqual(g.valve.sent, [True, False, True, False])
        self.assertFalse(g.is_active)

    def test_reversed_air_lines(self):
        g = self.gripper()
        g.CLOSE_ON = False
        g.grab()
        g.release()
        self.assertEqual(g.valve.sent, [False, True])

    def test_close_lets_the_line_go(self):
        g = self.gripper()
        valve = g.valve
        g.close()
        self.assertTrue(valve.closed)
        self.assertIsNone(g.valve)
        g.close()          # twice is fine

    def test_needs_no_arduino(self):
        g = self.ctl.PneumaticGripper()
        self.assertIsNone(g.signature)
        self.assertFalse(g.matches("belt=0"))


class ValveGpioTest(unittest.TestCase):
    def test_ioctl_numbers(self):
        import valve_gpio as vg
        # linux/gpio.h: GPIO_GET_LINEHANDLE_IOCTL = _IOWR(0xB4, 0x03, 364 bytes), SET_LINE_VALUES = _IOWR(0xB4, 0x09, 64)
        self.assertEqual(vg._GET_LINEHANDLE, 0xC16CB403)
        self.assertEqual(vg._SET_VALUES, 0xC040B409)


class DropOpenTest(WorkspaceTest):
    def test_servo_gripper_opens_fast_at_the_drop_then_speed_restored(self):
        import belt_pick as bp
        import threading
        ctl = self.ctl
        sys.modules.setdefault("gripper_v2_control", types.SimpleNamespace(R_ACC=41))
        writes = []
        att = ctl.ServoGripper.__new__(ctl.ServoGripper)   # no bus: only the speed / acc swap is tested
        att.lock = threading.Lock()
        att.g = types.SimpleNamespace(speed=1500, ids=(1, 2), bus=types.SimpleNamespace(
            write=lambda i, addr, data: writes.append((i, addr, data[0]))))
        seen = []
        att.release = lambda: seen.append((att.g.speed, list(writes)))
        bp.release_fast(att)
        self.assertEqual(seen, [(round(bp.DROP_OPEN * bp.SERVO_MAX_SPEED), [(1, 41, bp.DROP_ACC), (2, 41, bp.DROP_ACC)])])
        self.assertEqual(att.g.speed, 1500)
        self.assertEqual(writes[2:], [(1, 41, bp.SERVO_ACC), (2, 41, bp.SERVO_ACC)])


def ctl_home_z():
    import controller
    return controller.HOME_POS[2]


def flat_cal(drop=(0.0, 200.0, -760.0)):
    """The rig's flat belt at Z -865, edges (walls) at robot Y 110 and -103.1."""
    outer, inner, middle = touches(z0=-865.0, zm=-865.0, z1=-865.0)
    return rc.calibrate(150.0, 500.0, outer, inner, middle, None if drop is None else list(drop))


def recording_picker(bp, cal, pos=None, walls=False):
    """Picker on a fake robot; c.sent gets every G01 as {"X", "Y", "Z", "W", "F"} and "release".
    walls True puts the side walls back (the rig has none since 2026-11-26; the code is kept)."""
    c = types.SimpleNamespace(pos=pos, at_home=False, sent=[])

    def robot_cmd(cmd):
        c.sent.append({k[0]: float(k[1:]) for k in cmd.split()[1:]})
        return True, []
    c.robot_cmd = robot_cmd
    c.att = types.SimpleNamespace(release=lambda: c.sent.append("release"))
    p = bp.Picker(c, cal)
    if walls:
        p.walls, p.has_walls = bp.Walls(cal), True
    p.radius = bp.reach_radius(cal)
    return p


class DropPathTest(WorkspaceTest):
    def test_drop_over_the_walls_and_back_down_between_them(self):
        import belt_pick as bp
        p = recording_picker(bp, flat_cal(), walls=True)
        walls = p.walls
        self.assertAlmostEqual(walls.over_z, -865.0 + bp.WALL_MM + bp.WALL_OVER_MM)
        wx, wy, wz = p.wait_point()
        self.assertAlmostEqual(wz, -865.0 + bp.HOVER_MM)
        p.drop()
        p.wait_pose()
        sent = p.c.sent
        # position unknown (None): it opens at the drop spot, before moving on
        self.assertEqual(sent[1], "release")
        moves = [m for m in sent if m != "release"]
        self.assertEqual(len(moves), 3)
        self.assertEqual([moves[0][k] for k in "XYF"], [0.0, 200.0, bp.DROP_FEED])   # saved drop Z ignored
        self.assertAlmostEqual(moves[0]["Z"], walls.drop_point((0.0, 200.0))[2])
        ax, ay, az = walls.above((wx, wy, wz))   # over the waiting point, X pulled in if out of reach up there
        self.assertEqual([moves[1][k] for k in "XY"], [round(ax, 2), round(ay, 2)])
        self.assertAlmostEqual(moves[1]["Z"], walls.over_z)
        self.assertEqual([moves[2][k] for k in "XYF"], [round(wx, 2), round(wy, 2), bp.DROP_FEED])   # straight down
        self.assertAlmostEqual(moves[2]["Z"], wz)


class TopReachTest(WorkspaceTest):
    def test_top_is_a_triangle_inside_the_measured_points(self):
        ctl = self.ctl
        # measured 2026-11-17 at Z -730: reached / refused radius per direction
        for deg, reached, refused in ((0, 152, 154), (45, 124, 126), (135, 124, 126), (270, 118, 120)):
            a = math.radians(deg)
            self.assertLessEqual(ctl.reach_at(math.cos(a), math.sin(a), -730.0), reached)   # never beyond a tried point
            self.assertFalse(ctl.reachable(refused * math.cos(a), refused * math.sin(a), -730.0))
        self.assertFalse(ctl.reachable(112.0, 84.0, -730.0))   # the lift the firmware refused that day
        self.assertTrue(ctl.reachable(0.0, 200.0, -730.0))     # +Y is a corner: the drop spot reaches the top
        self.assertFalse(ctl.reachable(0.0, 201.0, -730.0))    # nothing beyond TOP_CAP
        self.assertEqual(ctl.max_radius(-730.0), 116.0)        # the circle is the narrowest side


class TurnFeedTest(WorkspaceTest):
    def test_moves_that_turn_w_are_slower(self):
        import belt_pick as bp
        outer, inner, middle = touches(z0=-865.0, zm=-865.0, z1=-865.0)
        cal = rc.calibrate(150.0, 500.0, outer, inner, middle, None)
        feeds = []
        c = types.SimpleNamespace(pos=None, at_home=False,
                                  robot_cmd=lambda cmd: (feeds.append(float(cmd.split("F")[-1])), (True, []))[1])
        p = bp.Picker(c, cal)
        p.goto_xyz(100.0, 30.0, -825.0, 40.0, 900.0)    # turns 40 deg
        p.goto_xyz(120.0, 30.0, -825.0, 40.0, 900.0)    # same W
        self.assertEqual(feeds, [900.0 * bp.W_TURN_FEED, 900.0])


class OpenEarlyTest(WorkspaceTest):
    def test_drop_opens_before_arriving_so_the_piece_is_thrown(self):
        import belt_pick as bp
        import time
        cal = flat_cal()   # drop Y 200, wall at Y 110
        events = []
        start = (0.0, 0.0, -865.0 + bp.WALL_MM + bp.WALL_OVER_MM)
        p = recording_picker(bp, cal, pos=start)
        move_s = p.move_time(start, p.walls.drop_point((0.0, 200.0)))
        t0 = time.time()

        def robot_cmd(cmd):
            time.sleep(move_s)   # the move takes as long as estimated, Ok on arrival
            events.append(("arrived", time.time() - t0))
            return True, []
        p.c.robot_cmd = robot_cmd
        p.c.att = types.SimpleNamespace(release=lambda: events.append(("open", time.time() - t0)))
        p.drop()
        p.opening.join()
        self.assertEqual([e[0] for e in events], ["open", "arrived"])
        self.assertAlmostEqual(events[0][1], move_s - bp.DROP_EARLY_S, delta=0.03)

    def test_never_opens_before_it_is_past_the_wall(self):
        import belt_pick as bp
        walls = bp.Walls(flat_cal())
        z = walls.over_z
        # starting right at the wall face: the linear estimate is DROP_PAST_WALL_MM in at 30/90 of the move
        d = walls.open_delay((0.0, 110.0, z), (0.0, 200.0, z), 1.0)
        self.assertAlmostEqual(d, max(1.0 - bp.DROP_EARLY_S, bp.DROP_PAST_WALL_MM / 90.0))
        # far inside the belt, the wall limit is later than DROP_EARLY_S before arrival
        d = walls.open_delay((0.0, -100.0, z), (0.0, 200.0, z), 0.3)
        self.assertAlmostEqual(d, 0.3 * (110.0 + bp.DROP_PAST_WALL_MM + 100.0) / 300.0)


class LiftTest(WorkspaceTest):
    def test_lift_goes_toward_the_drop_and_is_over_the_wall_before_reaching_it(self):
        import belt_pick as bp
        walls = bp.Walls(flat_cal())
        grip = (-30.0, -20.0, -864.0)
        x, y, z = walls.lift_point(grip, (0.0, 200.0), 0.0)
        self.assertAlmostEqual(z, ctl_home_z())   # crosses at the robot's top
        self.assertAlmostEqual(y, walls.room(0.0)[1] - 0.5)
        self.assertGreater(x, grip[0])   # X moves toward the drop's too
        self.assertTrue(walls.path_clear(grip, (x, y, z), 0.0, 0.0))
        self.assertTrue(self.ctl.reachable(x, y, z))
        # far along X it is pulled in toward 0 to stay in reach up there
        far = walls.lift_point((-250.0, 0.0, -864.0), (0.0, 200.0), 0.0)
        self.assertTrue(self.ctl.reachable(*far))
        self.assertAlmostEqual(far[1], walls.room(0.0)[1] - 0.5)
        # a grip already at the edge of the room goes straight up
        edge = (-30.0, walls.room(0.0)[1] - 0.5, -864.0)
        self.assertEqual(walls.lift_point(edge, (0.0, 200.0), 0.0), walls.above(edge))

    def test_drop_is_as_high_as_the_drop_spot_is_reachable(self):
        import belt_pick as bp
        walls = bp.Walls(flat_cal())
        x, y, z = walls.drop_point((0.0, 200.0))
        self.assertTrue(self.ctl.reachable(x, y, z))
        self.assertFalse(self.ctl.reachable(x, y, z + 0.5))
        self.assertGreaterEqual(z, walls.over_z)
        with self.assertRaises(RuntimeError):
            walls.drop_point((0.0, 400.0))

    def test_approach_runs_at_full_feed_even_when_turning(self):
        import belt_pick as bp
        p = recording_picker(bp, flat_cal(), pos=(0.0, 0.0, -825.0))
        p.goto_xyz(100.0, 0.0, -825.0, 40.0, 900.0, slow_turns=False)
        self.assertEqual(p.c.sent[-1]["F"], 900.0)
        self.assertGreater(bp.DESCEND_S, bp.HOVER_MM / bp.DESCEND_FEED)   # acceleration: slower than F alone


class WallTest(WorkspaceTest):
    """The side walls: nothing below their top + WALL_OVER_MM may come near them."""

    def assert_all_moves_clear(self, p, start, w=0.0):
        """Replay the G01s the fake robot got: every straight move must keep off the walls."""
        for m in (m for m in p.c.sent if m != "release"):
            end = (m["X"], m["Y"], m["Z"])
            w_end = m["W"] - self.ctl.W_ZERO
            self.assertTrue(p.walls.path_clear(start, end, w, w_end), f"{start} -> {end} hits a wall")
            start, w = end, w_end

    def test_room_between_the_walls_depends_on_how_the_fingers_are_turned(self):
        import belt_pick as bp
        walls = bp.Walls(flat_cal())
        self.assertEqual((walls.lo, walls.hi), (-103.1, 110.0))
        lo, hi = walls.room(0.0)   # fingers across the belt
        self.assertAlmostEqual(hi, 110.0 - bp.TOOL_ACROSS_MM - bp.WALL_SIDE_MM)
        lo90, hi90 = walls.room(90.0)   # fingers along the belt
        self.assertAlmostEqual(hi90, 110.0 - bp.TOOL_ALONG_MM - bp.WALL_SIDE_MM)
        diagonal = math.hypot(bp.TOOL_ACROSS_MM, bp.TOOL_ALONG_MM)   # widest on the way from 90 to 0
        self.assertAlmostEqual(walls.room(90.0, 0.0)[1], 110.0 - diagonal - bp.WALL_SIDE_MM, places=1)
        self.assertTrue(walls.clear((0.0, 300.0, walls.over_z), 0.0))    # over the walls: anywhere
        self.assertFalse(walls.clear((0.0, 110.0, walls.over_z - 1), 0.0))
        self.assertTrue(walls.clear((0.0, hi90, -860.0), 90.0))
        self.assertFalse(walls.clear((0.0, hi90, -860.0), 0.0))

    def test_object_near_a_wall_is_gripped_off_its_midpoint_or_skipped(self):
        import belt_pick as bp
        p = recording_picker(bp, flat_cal(), walls=True)
        y_edge_mm = float(p.cal.to_belt(0.0, p.walls.room(0.0)[1])[1])   # closest belt y at W 0
        self.assertAlmostEqual(p.pick_y({"y_mm": 110.0}, 0.0), 110.0)   # middle: unchanged
        self.assertAlmostEqual(p.pick_y({"y_mm": y_edge_mm - 5}, 0.0), y_edge_mm, delta=0.6)   # 0.5 mm inside
        self.assertIsNone(p.pick_y({"y_mm": y_edge_mm - bp.EDGE_SHIFT_MAX_MM - 5}, 0.0))
        self.assertIsNotNone(p.pick_y({"y_mm": y_edge_mm - bp.EDGE_SHIFT_MAX_MM - 5}, 90.0))   # lying across the belt
        self.assertIsNone(p.pick_y({"y_mm": 0.0}, 0.0))   # at the wall, fingers across the belt

    def test_to_an_object_from_the_drop_goes_over_the_wall_then_down(self):
        import belt_pick as bp
        p = recording_picker(bp, flat_cal(), pos=(0.0, 200.0, -865.0 + bp.WALL_MM + bp.WALL_OVER_MM), walls=True)
        start = p.c.pos
        target = p.above(700.0, 60.0, bp.HOVER_MM)
        p.goto_xyz(*target, 30.0)
        moves = p.c.sent
        self.assertEqual(len(moves), 2)
        self.assertAlmostEqual(moves[0]["Z"], p.walls.over_z)
        self.assertEqual([moves[0][k] for k in "XY"], [round(target[0], 2), round(target[1], 2)])
        self.assert_all_moves_clear(p, start)
        self.assertGreater(p.route_time(start, target, 30.0), p.move_time(start, target))

    def test_between_the_walls_it_moves_straight_or_turns_first(self):
        import belt_pick as bp
        p = recording_picker(bp, flat_cal(), pos=(0.0, 0.0, -825.0), walls=True)
        p.goto_xyz(-50.0, 30.0, -825.0, 0.0)
        self.assertEqual(len(p.c.sent), 1)
        lo90, hi90 = p.walls.room(90.0)
        p.goto_xyz(-60.0, hi90, -825.0, 90.0)   # close to the wall only once turned
        self.assertEqual(len(p.c.sent), 3)
        self.assertEqual([p.c.sent[1][k] for k in "XY"], [-50.0, 30.0])   # turned in place first
        self.assert_all_moves_clear(p, (0.0, 0.0, -825.0))

    def test_lift_after_the_grip_stays_in_reach(self):
        import belt_pick as bp
        walls = bp.Walls(flat_cal())
        x, y, z = walls.above((280.0, 50.0, -864.0))
        self.assertEqual((y, z), (50.0, walls.over_z))
        self.assertLess(x, 280.0)
        self.assertTrue(self.ctl.reachable(x, y, z))
        with self.assertRaises(RuntimeError):
            walls.above((0.0, 400.0, -864.0))

    def test_a_target_on_a_wall_is_refused(self):
        import belt_pick as bp
        p = recording_picker(bp, flat_cal(), pos=(0.0, 0.0, -825.0), walls=True)
        with self.assertRaises(RuntimeError):
            p.goto_xyz(0.0, 105.0, -825.0, 0.0)
        self.assertEqual(p.c.sent, [])

    def test_start_check_goes_over_both_walls_then_down_in_the_middle(self):
        import belt_pick as bp
        p = recording_picker(bp, flat_cal(), pos=self.ctl.HOME_POS, walls=True)
        old, bp.CHECK_PAUSE_S = bp.CHECK_PAUSE_S, 0.0
        try:
            p.check_start()
        finally:
            bp.CHECK_PAUSE_S = old
        moves = p.c.sent
        self.assertEqual([round(m["Y"], 1) for m in moves[:2]], [110.0, -103.1])   # over each wall's face
        self.assertTrue(all(abs(m["Z"] - p.walls.over_z) < 0.01 for m in moves[:3]))
        self.assertEqual([moves[-1][k] for k in "XY"], [0.0, round(p.cal.middle()[1], 2)])
        self.assertAlmostEqual(moves[-1]["Z"], -865.0 + bp.CHECK_ABOVE_MM)
        self.assert_all_moves_clear(p, self.ctl.HOME_POS)

    def test_gripper_stays_fully_open_for_a_grip_off_the_midpoint(self):
        import belt_pick as bp
        p = recording_picker(bp, flat_cal())
        att = self.ctl.ServoGripper.__new__(self.ctl.ServoGripper)
        fractions = []
        att.close_to = fractions.append
        p.c.att = att
        for fraction in (bp.PRECLOSE, 0.0):
            p.prepare_gripper(fraction)
            p.gripper_ready()
        self.assertEqual(fractions, [bp.PRECLOSE, 0.0])

    def test_drop_after_a_pick_keeps_off_the_walls(self):
        import belt_pick as bp
        p = recording_picker(bp, flat_cal(), pos=(-30.0, 50.0, -864.0))   # just gripped
        start = p.c.pos
        p.goto_xyz(*p.walls.above(start), 0.0)
        p.drop()
        p.wait_pose()
        self.assert_all_moves_clear(p, start)


class NoWallsTest(WorkspaceTest):
    """Start question answered "no walls": straight moves, low start check, throw at the grip's X."""

    def picker(self, pos):
        import belt_pick as bp
        p = recording_picker(bp, flat_cal(), pos=pos)
        p.walls = bp.Walls(p.cal, present=False)
        return bp, p

    def test_start_check_goes_down_at_both_edges(self):
        bp, p = self.picker(self.ctl.HOME_POS)
        old, bp.CHECK_PAUSE_S = bp.CHECK_PAUSE_S, 0.0
        try:
            p.check_start()
        finally:
            bp.CHECK_PAUSE_S = old
        moves = p.c.sent
        self.assertEqual(len(moves), 3)   # straight to each: no climb over walls
        self.assertEqual([round(m["Y"], 1) for m in moves], [110.0, -103.1, round(p.cal.middle()[1], 1)])
        self.assertTrue(all(abs(m["Z"] - (-865.0 + bp.CHECK_ABOVE_MM)) < 0.01 for m in moves))

    def test_object_at_the_edge_is_gripped_at_its_midpoint(self):
        bp, p = self.picker(None)
        self.assertAlmostEqual(p.pick_y({"y_mm": 3.0}, 0.0), 3.0)

    def test_throw_goes_straight_across_at_the_grip_x(self):
        bp, p = self.picker((-80.0, 20.0, -864.0))   # just gripped
        p.drop()
        p.opening.join()
        moves = [m for m in p.c.sent if m != "release"]
        self.assertEqual(len(moves), 1)
        self.assertEqual([moves[0][k] for k in "XYF"], [-80.0, 200.0, bp.DROP_FEED])
        self.assertAlmostEqual(moves[0]["Z"], -865.0 + bp.THROW_ABOVE_MM)
        self.assertIn("release", p.c.sent)

    def test_throw_x_pulled_in_when_out_of_reach(self):
        bp, p = self.picker(None)
        x, y, z = p.walls.drop_point((-280.0, 200.0))
        self.assertTrue(self.ctl.reachable(x, y, z))
        self.assertLess(abs(x), 280.0)
        self.assertFalse(self.ctl.reachable(x - 1.0, y, z))

    def test_opens_past_the_belt_edge(self):
        bp, p = self.picker(None)
        z = -785.0
        d = p.walls.open_delay((0.0, 20.0, z), (0.0, 200.0, z), 1.0)
        self.assertAlmostEqual(d, max(1.0 - bp.DROP_EARLY_S, (110.0 + bp.DROP_PAST_WALL_MM - 20.0) / 180.0))


class PlanHoverTest(WorkspaceTest):
    """Where the robot waits for an object: the earliest spot in the reach it can get to in time."""

    def picker(self, pos):
        import belt_pick as bp
        outer, inner, middle = touches(z0=-865.0, zm=-865.0, z1=-865.0)
        cal = rc.calibrate(150.0, 500.0, outer, inner, middle, [0.0, 200.0, -760.0])
        c = types.SimpleNamespace(robot_cmd=lambda cmd: (True, []), pos=pos, at_home=False, att=None)
        p = bp.Picker(c, cal)
        p.radius = bp.reach_radius(cal)
        return bp, p

    def pick(self, x_now, y_mm=110.0, speed=300.0, now=1000.0, line=650.0):
        return {"id": 1, "y_mm": y_mm, "angle_deg": None, "line": line, "t_pick": now + (line - x_now) / speed}

    def test_far_upstream_object_is_caught_at_the_start_of_the_reach(self):
        bp, p = self.picker(None)
        x_in, _ = p.cal.reach(110.0, p.radius)
        x, y = p.plan_hover(self.pick(x_now=0.0), 300.0, now=1000.0)
        self.assertAlmostEqual(x, x_in + bp.PICK_INSIDE_MM)
        self.assertEqual(y, 110.0)

    def test_close_object_is_caught_further_along_and_the_robot_is_there_first(self):
        import belt_pick as bp
        bp, p = self.picker((0.0, -200.0, -865.0 + bp.WALL_MM + bp.WALL_OVER_MM))   # a drop spot past the far wall, over the walls
        p.walls, p.has_walls = bp.Walls(p.cal), True   # this test is about the walls (none on the rig since 2026-11-26)
        x_in, _ = p.cal.reach(110.0, p.radius)
        pick = self.pick(x_now=x_in + bp.PICK_INSIDE_MM, y_mm=150.0)
        x, _ = p.plan_hover(pick, 300.0, now=1000.0)
        self.assertGreater(x, x_in + bp.PICK_INSIDE_MM)
        target = p.above(x, 150.0, bp.HOVER_MM)
        self.assertEqual(len(p.route(p.c.pos, 0.0, target, 0.0)), 2)   # over the wall, then down
        arrive = 1000.0 + p.route_time(p.c.pos, target, 0.0) + bp.SETTLE_S
        object_there = pick["t_pick"] + (x - pick["line"]) / 300.0
        self.assertLessEqual(arrive, object_there)
        self.assertGreater(arrive, object_there - 2 * bp.PLAN_STEP_MM / 300.0)   # and no later spot than needed

    def test_object_near_the_end_of_the_reach_has_no_spot(self):
        bp, p = self.picker((0.0, 0.0, -825.0))
        _, x_out = p.cal.reach(110.0, p.radius)
        self.assertIsNone(p.plan_hover(self.pick(x_now=x_out - 20), 300.0, now=1000.0))

    def test_after_a_drop_it_goes_straight_to_the_next_object_and_waits_only_when_there_is_none(self):
        import time
        bp, p = self.picker((0.0, 200.0, -825.0))
        x_in, _ = p.cal.reach(110.0, p.radius)
        line = 650.0
        events = []

        def payload(*ids):
            now = time.time()
            return {"speed_mm_s": 300.0, "pick_line_mm": line,
                    "picks": [{"id": i, "y_mm": 110.0, "angle_deg": None, "t_pick": now + (line - x_in + 100 * i) / 300.0} for i in ids]}
        feeds = iter([payload(1, 2), payload(2), payload(2), payload(), payload()])

        class Stop(Exception):
            pass

        def fetch():
            try:
                return next(feeds)
            except StopIteration:
                raise Stop
        p.pick = lambda pick, speed, x: events.append(("pick", pick["id"])) or True
        p.drop = lambda: events.append("drop")
        p.wait_pose = lambda: events.append("wait")
        old_fetch, bp.fetch = bp.fetch, fetch
        try:
            with self.assertRaises(Stop):
                p.run()
        finally:
            bp.fetch = old_fetch
        self.assertEqual(events, ["wait", ("pick", 1), "drop", ("pick", 2), "drop", "wait"])


class FitWTest(unittest.TestCase):
    def test_sign_and_offset_from_two_angles(self):
        angles = [10.0, 70.0, -40.0]
        ws = [rc.wrap_w(-a + 3.0) for a in angles]
        sign, offset, rms = rc.fit_w(angles, ws)
        self.assertEqual(sign, -1.0)
        self.assertAlmostEqual(offset, 3.0, places=6)
        self.assertLess(rms, 1e-6)

    def test_angles_wrap_over_180_degrees(self):
        sign, offset, _ = rc.fit_w([85.0, -60.0], [rc.wrap_w(85.0 + 10.0), -50.0])
        self.assertEqual(sign, 1.0)
        self.assertAlmostEqual(offset, 10.0, places=6)

    def test_close_angles_keep_the_current_sign(self):
        sign, offset, _ = rc.fit_w([30.0, 35.0], [-28.0, -33.0], current_sign=-1.0)
        self.assertEqual(sign, -1.0)
        self.assertAlmostEqual(offset, 2.0, places=6)


if __name__ == "__main__":
    unittest.main()


class GripWaitTest(WorkspaceTest):
    def test_pending_waits_none_is_skipped_once_ok_and_old_entries_are_taken(self):
        import belt_pick as bp
        done = set()
        self.assertTrue(bp.grip_wait({"id": 1, "grip_status": "pending"}, done))
        self.assertNotIn(1, done)
        self.assertTrue(bp.grip_wait({"id": 2, "grip_status": "none"}, done))
        self.assertIn(2, done)
        self.assertFalse(bp.grip_wait({"id": 3, "grip_status": "ok"}, done))
        self.assertFalse(bp.grip_wait({"id": 4}, done))   # tracker without outlines: centre

    def test_tool_size_comes_from_the_gripper_spec(self):
        import belt_pick as bp
        import gripper_spec
        self.assertEqual(bp.TOOL_ACROSS_MM, gripper_spec.OPEN_GAP_MM / 2 + gripper_spec.FINGER_THICK_MM)
        self.assertEqual(bp.TOOL_ALONG_MM, gripper_spec.TOOL_WIDTH_MM / 2)

    def test_wide_grips_and_grips_off_the_grip_point_come_down_fully_open(self):
        import belt_pick as bp
        self.assertEqual(bp.approach_close({"thin": True}, False), bp.PRECLOSE)
        self.assertEqual(bp.approach_close({}, False), bp.PRECLOSE)          # no grip info: as before
        self.assertEqual(bp.approach_close({"thin": False}, False), 0.0)
        self.assertEqual(bp.approach_close({"thin": True}, True), 0.0)

    def test_low_confidence_is_skipped_only_when_a_minimum_is_set(self):
        import belt_pick as bp
        done = set()
        self.assertFalse(bp.grip_wait({"id": 1, "grip_status": "ok", "conf": 0.3}, done))
        old, bp.PICK_MIN_CONF = bp.PICK_MIN_CONF, 0.5
        try:
            self.assertTrue(bp.grip_wait({"id": 1, "grip_status": "ok", "conf": 0.3}, done))
            self.assertIn(1, done)
            self.assertFalse(bp.grip_wait({"id": 2, "grip_status": "ok", "conf": 0.8}, done))
        finally:
            bp.PICK_MIN_CONF = old
