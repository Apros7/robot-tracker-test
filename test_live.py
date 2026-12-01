import unittest

import belt_tracker
import live


def box(x1, y1, x2, y2, confidence=0.5, name="knife"):
    return {"x": (x1 + x2) / 2, "y": (y1 + y2) / 2, "width": x2 - x1, "height": y2 - y1, "confidence": confidence, "class": name}


class DropContainedTest(unittest.TestCase):
    def test_box_inside_another_is_dropped_and_the_outer_kept(self):
        outer = box(100, 100, 300, 200, confidence=0.3, name="cutlery")
        inner = box(120, 110, 220, 190, confidence=0.9)
        self.assertEqual(live.drop_contained([inner, outer]), [outer])

    def test_identical_boxes_keep_the_more_confident(self):
        low = box(100, 100, 300, 200, confidence=0.2, name="cutlery")
        high = box(100, 100, 300, 200, confidence=0.6)
        self.assertEqual(live.drop_contained([low, high]), [high])

    def test_separate_and_partly_overlapping_boxes_are_kept(self):
        a = box(100, 100, 200, 200)
        b = box(150, 150, 250, 250)
        c = box(400, 100, 500, 200)
        self.assertEqual(live.drop_contained([a, b, c]), [a, b, c])


class DropEdgeCutTest(unittest.TestCase):
    crop = (100, 100, 400, 500)

    def test_belt_down_the_image_drops_boxes_cut_by_the_top_or_bottom(self):
        whole = box(150, 200, 350, 300)
        entering = box(150, 100, 350, 180)
        leaving = box(150, 420, 350, 500)
        side = box(100, 200, 200, 300)   # touches a side edge: not cut along the belt
        kept = live.drop_edge_cut([whole, entering, leaving, side], self.crop, (0.0, 1.0))
        self.assertEqual(kept, [whole, side])

    def test_belt_across_the_image_drops_boxes_cut_by_the_left_or_right(self):
        whole = box(150, 200, 350, 300)
        leaving = box(320, 200, 400, 300)
        top = box(150, 100, 350, 200)
        kept = live.drop_edge_cut([whole, leaving, top], self.crop, (-1.0, 0.1))
        self.assertEqual(kept, [whole, top])


class MeasurePointTest(unittest.TestCase):
    def test_clicked_pixel_gets_its_belt_mm_and_is_kept(self):
        point = live.measure_point([320.0, 240.0])
        x_mm, y_mm = belt_tracker.to_belt_mm([[320.0, 240.0]])[0]
        self.assertAlmostEqual(point["x_mm"], round(float(x_mm), 1))
        self.assertAlmostEqual(point["y_mm"], round(float(y_mm), 1))
        self.assertEqual(live._status["point"], point)

    def test_camera_fingerprint_changes_with_the_calibration(self):
        old = live._status["calibration"]
        try:
            first = live.camera_cal_id()
            live._status["calibration"] = {"pixel_pts": [[0, 0]], "belt_mm": [[1, 1]]}
            self.assertNotEqual(live.camera_cal_id(), first)
        finally:
            live._status["calibration"] = old


class ApplySettingsTest(unittest.TestCase):
    def test_lens_and_calibration_in_one_update(self):
        # the calibration branch once named a local `calibration`, hiding the module the lens check uses
        old = {k: live._status[k] for k in ("calibration", "lens")}
        lens = {"size": [640, 400], "matrix": [[300.0, 0, 320], [0, 300.0, 200], [0, 0, 1]], "dist": [0, 0, 0, 0, 0]}
        cal = {"pixel_pts": [[0, 0], [0, 400], [100, 400], [100, 0]], "belt_mm": [[0, 0], [600, 0], [600, 220], [0, 220]]}
        try:
            live.apply_settings({"calibration": cal, "lens": lens}, save=False)
            self.assertEqual(live._status["lens"], lens)
            live.apply_settings({"lens": lens}, save=False)
        finally:
            live.apply_settings(old, save=False)


class RecordCropsTest(unittest.TestCase):
    def test_offers_the_saved_rectangle_else_the_detection_crop(self):
        import numpy as np
        old = (live._clean_frame, live._status["crop"], live._status["record_crop"])
        try:
            live._clean_frame = np.zeros((400, 640, 3), np.uint8)
            live.apply_settings({"crop": [10, 20, 300, 380], "record_crop": None}, save=False)
            self.assertEqual(live.record_crops(), {"record_crop": [10, 20, 300, 380], "detection_crop": [10, 20, 300, 380], "view": [640, 400]})
            live.apply_settings({"record_crop": [500, 390, 100, 50]}, save=False)
            self.assertEqual(live.record_crops()["record_crop"], [100, 50, 500, 390])
            live.apply_settings({"crop": None, "record_crop": None}, save=False)
            self.assertEqual(live.record_crops()["record_crop"], [0, 0, 640, 400])
        finally:
            live._clean_frame = old[0]
            live.apply_settings({"crop": old[1], "record_crop": old[2]}, save=False)


class MaskOutlineTest(unittest.TestCase):
    def test_largest_blob_becomes_the_polygon_and_gives_the_angle(self):
        import cv2
        import numpy as np
        mask = np.zeros((300, 400), np.uint8)
        # A long bar turned 30 deg (image y down), plus a small speck that must be ignored.
        box = cv2.boxPoints(((200, 150), (200, 20), 30)).astype(np.int32)
        cv2.fillPoly(mask, [box], 1)
        mask[10:14, 10:14] = 1
        polygon = live.mask_outline(mask)
        self.assertEqual(polygon.dtype, np.float32)
        np.testing.assert_allclose(polygon.mean(axis=0), [200, 150], atol=3)
        m = cv2.moments(polygon.reshape(-1, 1, 2))
        angle = 0.5 * np.degrees(np.arctan2(2 * m["mu11"], m["mu20"] - m["mu02"]))
        self.assertAlmostEqual(angle, 30, delta=1)

    def test_empty_mask_gives_none(self):
        import numpy as np
        self.assertIsNone(live.mask_outline(np.zeros((50, 50), np.float32)))


if __name__ == "__main__":
    unittest.main()


class FullResolutionTest(unittest.TestCase):
    def test_view_is_640_wide_and_a_full_res_detection_lands_on_the_same_view_pixel(self):
        import numpy as np
        full = np.zeros((1536, 2048, 3), np.uint8)
        view, scale = live.view_of(full)
        self.assertEqual(view.shape[:2], (480, 640))
        self.assertAlmostEqual(scale, 3.2)
        # A detection at full-res crop pixel (100, 200), crop starting at view (207, 43).
        hx1, hy1 = round(207 * scale), round(43 * scale)
        polygon = np.float32([[90, 190], [110, 190], [110, 210], [90, 210]])
        pred = {"x": 100.0, "y": 200.0, "width": 20.0, "height": 20.0, "confidence": 0.5, "class": "fork", "polygon": polygon}
        moved = live.shift(pred, hx1, hy1, scale)
        self.assertAlmostEqual(moved["x"], (100 + hx1) / 3.2, places=4)
        self.assertAlmostEqual(moved["y"], (200 + hy1) / 3.2, places=4)
        self.assertAlmostEqual(moved["width"], 20 / 3.2, places=4)
        np.testing.assert_allclose(moved["polygon"].mean(axis=0), [moved["x"], moved["y"]], atol=1e-3)

    def test_a_640_wide_frame_is_used_as_it_is(self):
        import numpy as np
        frame = np.zeros((480, 640, 3), np.uint8)
        view, scale = live.view_of(frame)
        self.assertIs(view, frame)
        self.assertEqual(scale, 1.0)


class SegFromRotatedTest(unittest.TestCase):
    def test_outline_lands_back_on_the_unturned_crop(self):
        import cv2
        import numpy as np
        crop = np.zeros((100, 300), np.uint8)
        crop[20:40, 200:260] = 1                       # a bar in the crop as live.py sees it
        turned = cv2.rotate(crop, cv2.ROTATE_90_CLOCKWISE)   # what load_seg gives the model
        poly = live.seg_from_rotated(turned, crop.shape[0])
        self.assertAlmostEqual(float(poly[:, 0].min()), 200, delta=1)
        self.assertAlmostEqual(float(poly[:, 0].max()), 259, delta=1)
        self.assertAlmostEqual(float(poly[:, 1].min()), 20, delta=1)
        self.assertAlmostEqual(float(poly[:, 1].max()), 39, delta=1)


class CleanViewTest(unittest.TestCase):
    def test_thin_outline_outside_of_crop_darker_rest_untouched(self):
        import numpy as np
        frame = np.full((100, 200, 3), 200, np.uint8)
        poly = np.array([[20, 20], [60, 20], [60, 40], [20, 40]], np.float32)
        out = live.clean_view(frame, [{"x": 40, "y": 30, "width": 40, "height": 20, "confidence": 0.9, "polygon": poly}], (10, 10, 150, 90))
        self.assertEqual(out.shape, frame.shape)
        self.assertLess(out[5, 5].mean(), 150)           # outside the crop: darker
        self.assertEqual(out[80, 120].tolist(), [200, 200, 200])   # inside the crop, no detection: unchanged
        self.assertEqual(out[20, 40].tolist(), [255, 255, 255])   # on the outline: white
        self.assertEqual(out[30, 40].tolist(), [200, 200, 200])   # inside the outline: not filled
        self.assertEqual(frame[30, 40].tolist(), [200, 200, 200])   # the input is not drawn on


class RobotOverlayTest(unittest.TestCase):
    def test_robot_pose_geometry_and_draw(self):
        import numpy as np
        import belt_tracker
        import robot_calibration as rc

        # Belt +x runs right->left (640->0), belt +y runs top->bottom (30->330)
        old_h = belt_tracker.H.copy()
        try:
            belt_tracker.set_calibration(
                [[0.0, 30.0], [640.0, 30.0], [640.0, 330.0], [0.0, 330.0]],
                [[1280.0, 0.0], [0.0, 0.0], [0.0, 600.0], [1280.0, 600.0]],
            )
            cal = rc.RobotCal(
                860.0, [87.0, -133.0],
                [(0.0, -915.0), (110.5, -915.0), (221.0, -915.0)],
            )
            pose_x = {
                "active": True,
                "from_pos": [0.0, -23.0, -850.0],
                "pos": [10.0, -23.0, -850.0],
                "axis": "x", "dir": 1, "step": 10.0,
            }
            geom = live.robot_pose_geometry(pose_x, 640, 400, cal=cal)
            self.assertTrue(geom["has_cal"])
            self.assertEqual(geom["axis_label"], "X+")
            # DOWNSTREAM_X = -1: Robot X+ -> belt -x -> RIGHT in this camera
            self.assertEqual(geom["belt_dir"], "belt -x")
            self.assertEqual(geom["screen_dir"], "RIGHT")
            self.assertTrue(geom["on_frame"])

            pose_y = {
                "active": True,
                "from_pos": [0.0, -23.0, -850.0],
                "pos": [0.0, -33.0, -850.0],
                "axis": "y", "dir": -1, "step": 10.0,
            }
            geom_y = live.robot_pose_geometry(pose_y, 640, 400, cal=cal)
            self.assertEqual(geom_y["axis_label"], "Y-")
            # y_edges = [87, -133]: Robot Y- -> belt +y -> DOWN in this camera
            self.assertEqual(geom_y["belt_dir"], "belt +y")
            self.assertEqual(geom_y["screen_dir"], "DOWN")

            # Drawing modifies the frame cleanly without raising (both on-frame and off-frame)
            img = np.zeros((400, 640, 3), np.uint8)
            live.draw_robot_overlay(img, pose=pose_x, cal=cal)
            self.assertGreater(int(img.sum()), 0)

            off_pose = dict(pose_x, pos=[-1000.0, -23.0, -850.0], from_pos=[-990.0, -23.0, -850.0])
            img2 = np.zeros((400, 640, 3), np.uint8)
            live.draw_robot_overlay(img2, pose=off_pose, cal=cal)
            self.assertGreater(int(img2.sum()), 0)
        finally:
            belt_tracker.H = old_h


class StreamOptimizationTest(unittest.TestCase):
    def test_lazy_encode_and_clean_stream_downscale(self):
        import cv2
        import numpy as np
        old_full, old_clean, old_sw = live._full_viewers, live._clean_viewers, live._stream_width
        old_j, old_jc = live._jpeg, live._jpeg_clean
        try:
            live._jpeg = live._jpeg_clean = None
            live._full_viewers = 0
            live._clean_viewers = 1
            live._stream_width = 320
            full = np.full((400, 1280, 3), 50, np.uint8)
            clean = np.full((400, 640, 3), 120, np.uint8)
            # First publish populates both (cold cache), clean downscaled to 320x200
            live.publish(full, clean=clean)
            dec = cv2.imdecode(np.frombuffer(live._jpeg_clean, np.uint8), cv2.IMREAD_COLOR)
            self.assertEqual(dec.shape[:2], (200, 320))
            first_full = live._jpeg
            # Second publish with 0 full viewers skips re-encoding full stream, updates clean
            full2 = np.full((400, 1280, 3), 200, np.uint8)
            clean2 = np.full((400, 640, 3), 210, np.uint8)
            live.publish(full2, clean=clean2)
            self.assertIs(live._jpeg, first_full)
            # With a full viewer attached, full stream updates immediately
            live._full_viewers = 1
            live.publish(full2, clean=clean2)
            self.assertIsNot(live._jpeg, first_full)
        finally:
            live._full_viewers, live._clean_viewers, live._stream_width = old_full, old_clean, old_sw
            live._jpeg, live._jpeg_clean = old_j, old_jc
