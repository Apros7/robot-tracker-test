import unittest

import numpy as np

import belt_tracker


class BeltTrackerTest(unittest.TestCase):
    def setUp(self):
        belt_tracker.reset()
        belt_tracker._frame_size = None
        belt_tracker.PICK_LINE_MM = 900.0

    def test_round_trip_between_pixels_and_millimetres(self):
        millimetres = np.array([[120.0, 80.0], [400.0, 250.0]], np.float32)
        back = belt_tracker.to_belt_mm(belt_tracker.to_pixels(millimetres))
        np.testing.assert_allclose(back, millimetres, atol=0.05)

    def test_speed_and_pick_time_on_a_steady_belt(self):
        speed = 250.0
        x0, y_mm = 100.0, 80.0
        dt = 1 / 30
        rng = np.random.default_rng(0)
        last_t = 0.0
        for step in range(90):
            last_t = step * dt
            noisy = np.array([[x0 + speed * last_t, y_mm]]) + rng.normal(0, 0.2, size=(1, 2))
            belt_tracker.update(last_t, belt_tracker.to_pixels(noisy))

        self.assertIsNotNone(belt_tracker.belt_speed)
        self.assertAlmostEqual(belt_tracker.belt_speed, speed, delta=0.3)

        plan = belt_tracker.pick_plan()
        self.assertEqual(set(plan), {1})
        true_arrival = (belt_tracker.PICK_LINE_MM - x0) / speed
        self.assertAlmostEqual(plan[1]["t_pick"], true_arrival, delta=0.005)
        predicted = belt_tracker.predict_position(1, last_t + 0.5)
        self.assertAlmostEqual(predicted[0], x0 + speed * (last_t + 0.5), delta=1.0)

    def test_dropped_frame_keeps_the_track_and_a_blip_is_not_trusted(self):
        speed = 200.0
        dt = 1 / 30
        for step in range(20):
            if step == 8:
                continue
            t = step * dt
            centre = belt_tracker.to_pixels([[50 + speed * t, 100.0]])[0]
            extra = [centre]
            if step == 12:
                extra.append(belt_tracker.to_pixels([[10.0, 10.0]])[0])
            belt_tracker.update(t, np.array(extra, np.float32))
        self.assertEqual(len(belt_tracker.pick_plan()), 1)
        self.assertEqual(list(belt_tracker.history), [1])

    def _speed_error(self, duration, sigma):
        belt_tracker.reset()
        speed = 180.0
        dt = 1 / 30
        rng = np.random.default_rng(1)
        steps = int(duration / dt)
        for step in range(steps):
            t = step * dt
            noisy = np.array([[50 + speed * t, 120.0]]) + rng.normal(0, sigma, size=(1, 2))
            belt_tracker.update(t, belt_tracker.to_pixels(noisy))
        return abs(belt_tracker.belt_speed - speed)

    def test_a_longer_look_tightens_the_estimate(self):
        early = self._speed_error(0.5, 4.0)
        late = self._speed_error(4.0, 4.0)
        self.assertLess(late, early)
        self.assertLess(late, 1.0)

    def test_every_moving_object_keeps_its_prediction_for_three_seconds(self):
        speed = 200.0
        dt = 1 / 30
        last_t = 0.0
        for step in range(40):
            last_t = step * dt
            here = belt_tracker.to_pixels([[30 + speed * last_t, 90.0]])[0]
            other = belt_tracker.to_pixels([[30 + speed * last_t, 220.0]])[0]
            belt_tracker.update(last_t, np.array([here, other], np.float32))
        self.assertEqual(len(belt_tracker.history), 2)
        ids = {round(belt_tracker.predict_position(i, last_t)[1]): i for i in belt_tracker.history}
        self.assertEqual(set(ids), {90, 220})

        coast_t = last_t + 2.5
        belt_tracker.update(coast_t, np.zeros((0, 2), np.float32))
        for y_mm, track_id in ids.items():
            predicted = belt_tracker.predict_position(track_id, coast_t)
            self.assertAlmostEqual(predicted[0], 30 + speed * coast_t, delta=1.0)
            self.assertAlmostEqual(predicted[1], y_mm, delta=1.0)
        self.assertEqual([len(t["points"]) for t in belt_tracker.snapshot(coast_t)["tracks"]], [1, 1])

        # Past 3 s they keep coasting while they have not reached the pick line yet.
        belt_tracker.update(last_t + 3.05, np.zeros((0, 2), np.float32))
        self.assertLess(30 + speed * (last_t + 3.05), belt_tracker.PICK_LINE_MM)
        self.assertEqual(len(belt_tracker.history), 2)

        past = (belt_tracker.PICK_LINE_MM + belt_tracker.PAST_PICK_MM + 10 - 30) / speed
        belt_tracker.update(past, np.zeros((0, 2), np.float32))
        self.assertEqual(belt_tracker.history, {})
        self.assertIsNone(belt_tracker.predict_position(1, past))

    def test_objects_arriving_one_after_another_each_get_a_pick(self):
        # Three knives enter the view at different times and places, one fork lies still.
        speed, dt = 250.0, 1 / 15
        starts = {(0.0, 60.0): None, (0.4, 160.0): None, (0.8, 60.0): None}  # (entry time, y)
        still = belt_tracker.to_pixels([[150.0, 110.0]])[0]
        t = 0.0
        for step in range(30):
            t = step * dt
            points = [still]
            for t0, y_mm in starts:
                x_mm = -20 + speed * (t - t0)
                if 0 <= x_mm <= 300:  # in view
                    points.append(belt_tracker.to_pixels([[x_mm, y_mm]])[0])
            belt_tracker.update(t, np.array(points, np.float32))
        self.assertAlmostEqual(belt_tracker.belt_speed, speed, delta=1.0)
        plan = belt_tracker.pick_plan()
        self.assertEqual(len(plan), 3)
        found = sorted((entry["t_pick"], entry["y_mm"]) for entry in plan.values())
        for (t0, y_mm), (t_pick, y_found) in zip(sorted(starts), found):
            self.assertAlmostEqual(t_pick, t0 + (belt_tracker.PICK_LINE_MM + 20) / speed, delta=0.01)
            self.assertAlmostEqual(y_found, y_mm, delta=1.0)
        # The fork never got a track.
        for track_id in belt_tracker.history:
            self.assertGreater(abs(belt_tracker.predict_position(track_id, t)[0] - 150.0), 50)

    def test_two_objects_close_together_on_one_line_stay_apart(self):
        speed, dt = 250.0, 1 / 15
        for step in range(15):
            t = step * dt
            pair = [[20 + speed * t, 100.0], [-60 + speed * t, 103.0]]  # 80 mm apart along the belt
            belt_tracker.update(t, belt_tracker.to_pixels(pair))
        plan = sorted(belt_tracker.pick_plan().values(), key=lambda entry: entry["t_pick"])
        self.assertEqual(len(plan), 2)
        self.assertAlmostEqual(plan[1]["t_pick"] - plan[0]["t_pick"], 80 / speed, delta=0.01)

    def test_an_object_that_stops_loses_its_prediction(self):
        dt = 1 / 30
        for step in range(30):
            belt_tracker.update(step * dt, belt_tracker.to_pixels([[50 + 200.0 * step * dt, 100.0]]))
        self.assertEqual(len(belt_tracker.history), 1)
        for step in range(30, 60):
            belt_tracker.update(step * dt, belt_tracker.to_pixels([[50 + 200.0 * 29 * dt, 100.0]]))
        self.assertEqual(belt_tracker.history, {})
        self.assertEqual(belt_tracker.pick_plan(), {})

    def test_crossed_objects_stay_in_the_plan_until_past_pick_mm(self):
        # The robot's reach goes on past the tracker's pick line, so /pick keeps listing them.
        speed, dt = 300.0, 1 / 15
        for step in range(15):
            belt_tracker.update(step * dt, belt_tracker.to_pixels([[50 + speed * step * dt, 100.0]]))
        crossed = (belt_tracker.PICK_LINE_MM + 100 - 50) / speed
        plan = belt_tracker.snapshot(crossed)["plan"]
        self.assertEqual(len(plan), 1)
        self.assertAlmostEqual(next(iter(plan.values()))["t_pick"], crossed - 100 / speed, delta=0.01)
        beyond = (belt_tracker.PICK_LINE_MM + belt_tracker.PAST_PICK_MM + 10 - 50) / speed
        self.assertEqual(belt_tracker.snapshot(beyond)["plan"], {})

    def test_entered_speed_is_used_until_a_speed_is_measured(self):
        belt_tracker.manual_speed = 100.0
        self.addCleanup(setattr, belt_tracker, "manual_speed", None)
        self.assertEqual(belt_tracker.speed_source(), "entered")
        speed = 250.0
        dt = 1 / 30
        for step in range(30):
            belt_tracker.update(step * dt, belt_tracker.to_pixels([[50 + speed * step * dt, 100.0]]))
        self.assertEqual(belt_tracker.speed_source(), "measured")
        self.assertAlmostEqual(belt_tracker.snapshot(29 * dt)["speed"], speed, delta=1.0)

    def test_calibration_from_a_sheet(self):
        self.addCleanup(belt_tracker.set_calibration, belt_tracker.PIXEL_PTS.copy(), belt_tracker.BELT_MM.copy())
        # A4 sheet, belt running down the image at 2 px/mm, sheet 50 mm from the belt edge.
        pixels = [[400, 100], [400, 694], [180, 694], [180, 100]]
        belt = [[0, 50], [297, 50], [297, 160], [0, 160]]
        belt_tracker.set_calibration(pixels, belt)
        np.testing.assert_allclose(belt_tracker.to_belt_mm([[290, 397]]), [[148.5, 105.0]], atol=0.5)
        belt_tracker.configure_camera(640, 480)
        self.assertAlmostEqual(belt_tracker.PICK_LINE_MM, (480 - 100) / 2 + belt_tracker.PICK_DISTANCE_MM, delta=0.5)
        self.addCleanup(belt_tracker.set_pick_distance, belt_tracker.PICK_DISTANCE_MM)
        belt_tracker.set_pick_distance(427)
        self.assertAlmostEqual(belt_tracker.PICK_LINE_MM, (480 - 100) / 2 + 427, delta=0.5)

    def test_pick_line_is_measured_from_the_zero_point(self):
        self.addCleanup(belt_tracker.set_pick_zero, None)
        belt_tracker.configure_camera(640, 480)
        zero = belt_tracker.to_pixels([[120.0, 150.0]])[0]
        belt_tracker.set_pick_zero(zero)
        self.assertAlmostEqual(belt_tracker.PICK_LINE_MM, 120.0 + belt_tracker.PICK_DISTANCE_MM, delta=0.1)
        belt_tracker.set_pick_zero(None)
        self.assertAlmostEqual(belt_tracker.PICK_LINE_MM, belt_tracker.camera_corners_mm()[:, 0].max() + belt_tracker.PICK_DISTANCE_MM, delta=0.1)

    def _outline(self, centre, angle_deg, length=180.0, width=20.0):
        """Pixel outline of a knife-like rectangle lying on the belt."""
        axis = np.array([np.cos(np.radians(angle_deg)), np.sin(np.radians(angle_deg))])
        across = np.array([-axis[1], axis[0]])
        corners = [np.array(centre) + axis * a * length / 2 + across * b * width / 2 for a, b in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
        return belt_tracker.to_pixels(np.array(corners, np.float32))

    def test_pose_tells_the_two_diagonals_apart(self):
        # Both outlines have the same bounding box; only the outline gives the rotation.
        for angle in (35.0, -35.0):
            pose = belt_tracker.object_pose(self._outline((150.0, 120.0), angle))
            self.assertAlmostEqual(pose["angle_deg"], angle, delta=0.5)
            self.assertAlmostEqual(pose["x_mm"], 150.0, delta=0.5)
            self.assertAlmostEqual(pose["y_mm"], 120.0, delta=0.5)
            self.assertAlmostEqual(pose["length_mm"], 180.0, delta=1.0)
            self.assertAlmostEqual(pose["width_mm"], 20.0, delta=1.0)

    def test_pose_angle_wraps_at_ninety_degrees(self):
        pose = belt_tracker.object_pose(self._outline((150.0, 120.0), 90.0))
        self.assertAlmostEqual(abs(pose["angle_deg"]), 90.0, delta=0.5)
        self.assertAlmostEqual(belt_tracker.mean_angle([89.0, -89.0]), 90.0, delta=0.01)
        self.assertAlmostEqual(belt_tracker.mean_angle([10.0, 20.0]), 15.0, delta=0.01)

    def test_moving_object_gets_a_pickup_rotation(self):
        image = np.zeros((960, 640, 3), np.uint8)
        dt, speed = 1 / 13, 250.0
        for step in range(12):
            centre = (20 + speed * step * dt, 150.0)
            outline = self._outline(centre, 30.0)
            px = belt_tracker.to_pixels([centre])[0]
            pred = {"x": float(px[0]), "y": float(px[1]), "width": 40, "height": 120, "confidence": 0.8, "class": "knife", "polygon": outline}
            info = belt_tracker.annotate(image, 1000 + step * dt, [pred])
        plan = next(iter(info["plan"].values()))
        self.assertAlmostEqual(plan["angle_deg"], 30.0, delta=1.0)
        self.assertAlmostEqual(plan["y_mm"], 150.0, delta=1.0)
        self.assertAlmostEqual(plan["size_mm"][0], 180.0, delta=2.0)

    def test_prediction_follows_the_moving_knife_not_a_static_one(self):
        speed = 220.0
        dt = 1 / 20
        last_t = 0.0
        for step in range(30):
            last_t = step * dt
            static = belt_tracker.to_pixels([[80.0, 40.0]])[0]
            moving = belt_tracker.to_pixels([[20 + speed * last_t, 200.0]])[0]
            belt_tracker.update(last_t, np.array([static, moving], np.float32))
        samples = next(iter(belt_tracker.history.values()))
        self.assertAlmostEqual(samples[-1][1], 20 + speed * last_t, delta=20)
        self.assertAlmostEqual(samples[-1][2], 200.0, delta=15)

        coast_t = last_t + 1.0
        belt_tracker.update(coast_t, np.array([belt_tracker.to_pixels([[80.0, 40.0]])[0]], np.float32))
        predicted = belt_tracker.predict_position(next(iter(belt_tracker.history)), coast_t)
        self.assertIsNotNone(predicted)
        self.assertAlmostEqual(predicted[0], 20 + speed * coast_t, delta=30)
        self.assertAlmostEqual(predicted[1], 200.0, delta=20)

    def test_fast_belt_verifies_in_three_frames_and_across_empty_gap(self):
        # 400 mm/s belt at 5 fps (dt = 0.2 s, 80 mm/frame): verify fast trust & gap persistence
        speed, dt = 400.0, 0.20
        t = 0.0
        for step in range(4):
            t = step * dt
            belt_tracker.update(t, belt_tracker.to_pixels([[50.0 + speed * t, 120.0]]))
        self.assertEqual(len(belt_tracker.pick_plan()), 1)
        self.assertAlmostEqual(belt_tracker.belt_speed, speed, delta=1.0)
        # Empty-belt gap: history clears, belt_speed clears, but _last_speed remembers steady belt speed!
        t_gap = t + 10.0
        belt_tracker.update(t_gap, np.zeros((0, 2), np.float32))
        self.assertEqual(belt_tracker.history, {})
        # Next object on 400 mm/s belt: Frame 1 -> Frame 2 promotes immediately, Frame 3 is trusted!
        for k in range(3):
            tk = t_gap + (k + 1) * dt
            belt_tracker.update(tk, belt_tracker.to_pixels([[40.0 + speed * k * dt, 180.0]]))
            if k == 1:
                self.assertEqual(len(belt_tracker.history), 1)  # promoted on Frame 2!
        self.assertEqual(len(belt_tracker.pick_plan()), 1)      # trusted on Frame 3 (0.40 s)!
        # A 1-frame or 2-frame blip still is NOT trusted
        belt_tracker.update(t_gap + 5 * dt, belt_tracker.to_pixels([[200.0, 50.0]]))
        self.assertEqual(len(belt_tracker.pick_plan()), 1)

    def test_backward_glitch_cannot_poison_belt_speed(self):
        # An upstream/backward motion (-100 mm/s) must never become a track or poison _last_speed!
        dt = 0.15
        for step in range(6):
            belt_tracker.update(step * dt, belt_tracker.to_pixels([[300.0 - 100.0 * step * dt, 100.0]]))
        self.assertEqual(belt_tracker.history, {})
        self.assertIsNone(belt_tracker.belt_speed)
        # Immediately followed by a real downstream item (+350 mm/s): tracked & picked normally!
        t0 = 2.0
        for step in range(4):
            belt_tracker.update(t0 + step * dt, belt_tracker.to_pixels([[40.0 + 350.0 * step * dt, 150.0]]))
        self.assertEqual(len(belt_tracker.pick_plan()), 1)
        self.assertGreater(belt_tracker.belt_speed, 300.0)




class GripPlanTest(unittest.TestCase):
    def setUp(self):
        belt_tracker.reset()

    def info(self):
        return {"speed": 100.0, "tracks": [{"id": 1, "points": [], "x_mm": 0.0, "y_mm": 50.0}],
                "plan": {1: {"t_pick": 10.0, "y_mm": 50.0, "angle_deg": 5.0}}}

    def test_plan_moves_to_the_grip_point(self):
        belt_tracker._grips[1] = {"grip": {"dx_mm": 40.0, "dy_mm": -12.0, "angle_deg": 80.0, "width_mm": 9.0, "thin": True},
                                  "tries": 1, "busy": False, "t": 0.0}
        info = self.info()
        belt_tracker._apply_grips(info)
        plan = info["plan"][1]
        self.assertAlmostEqual(plan["t_pick"], 10.0 - 40.0 / 100.0)   # 40 mm further along: 0.4 s sooner
        self.assertAlmostEqual(plan["y_mm"], 38.0)
        self.assertEqual(plan["angle_deg"], 80.0)
        self.assertEqual((plan["grip_status"], plan["width_mm"], plan["thin"]), ("ok", 9.0, True))

    def test_pending_until_checked_then_none(self):
        belt_tracker._grips[1] = {"grip": None, "tries": 0, "busy": True, "t": 0.0}
        info = self.info()
        belt_tracker._apply_grips(info)
        self.assertEqual(info["plan"][1]["grip_status"], "pending")
        self.assertEqual(info["plan"][1]["t_pick"], 10.0)
        belt_tracker._grips[1].update(tries=belt_tracker.GRIP_GIVE_UP, busy=False)
        info = self.info()
        belt_tracker._apply_grips(info)
        self.assertEqual(info["plan"][1]["grip_status"], "none")

    def test_a_track_without_outlines_keeps_its_centre_and_no_status(self):
        info = self.info()
        belt_tracker._apply_grips(info)
        self.assertNotIn("grip_status", info["plan"][1])
        self.assertEqual(info["plan"][1]["t_pick"], 10.0)

    def test_worker_stores_the_grip_relative_to_the_outline_centre(self):
        import time
        import cv2
        bar = cv2.boxPoints(((300.0, 100.0), (150.0, 8.0), 0.0))
        belt_tracker._grips[7] = {"grip": None, "tries": 0, "busy": True, "t": 0.0}
        belt_tracker._grip_jobs.put((7, bar, (300.0, 100.0), []))
        deadline = time.time() + 5
        while belt_tracker._grips[7]["tries"] == 0 and time.time() < deadline:
            time.sleep(0.02)
        g = belt_tracker._grips[7]["grip"]
        self.assertIsNotNone(g)
        self.assertLess(abs(g["dx_mm"]) + abs(g["dy_mm"]), 6)
        self.assertLess(abs((g["angle_deg"] + 90) % 180 - 90), 6)

    def test_plan_gets_the_mean_detection_confidence(self):
        belt_tracker._confs[1] = [0.5, 0.7, 0.9]
        info = self.info()
        belt_tracker._apply_grips(info)
        self.assertAlmostEqual(info["plan"][1]["conf"], 0.7)
        self.assertEqual(info["plan"][1]["detections"], 3)

    def test_a_box_without_outline_becomes_an_obstacle_outline(self):
        pred = {"x": 100.0, "y": 100.0, "width": 20.0, "height": 10.0, "polygon": None}
        outline = belt_tracker._outline_mm(pred)
        self.assertEqual(outline.shape, (4, 2))
        np.testing.assert_allclose(outline.mean(axis=0), belt_tracker.to_belt_mm(np.float32([[100.0, 100.0]]))[0], atol=1e-3)

    def test_small_wire_under_40x20_mm_is_marked_too_small(self):
        self.assertTrue(belt_tracker.is_too_small((35.0, 12.0)))   # < 40 and < 20 -> ignore
        self.assertFalse(belt_tracker.is_too_small((45.0, 10.0)))  # >= 40 -> keep
        self.assertFalse(belt_tracker.is_too_small((35.0, 22.0)))  # >= 20 on short side -> keep
        info = self.info()
        info["plan"][1]["size_mm"] = (32.0, 11.0)
        belt_tracker._apply_grips(info)
        self.assertEqual(info["plan"][1]["grip_status"], "too_small")
