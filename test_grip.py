import unittest

import cv2
import numpy as np

import grip


def bar(cx, cy, length, width, angle_deg):
    return cv2.boxPoints(((cx, cy), (length, width), angle_deg))


def u_shape(inner, arm=120.0, t=8.0, x0=100.0, y0=100.0):
    """A U opening towards +y: bottom along x, arms along y, `inner` mm between the arms."""
    w = inner + 2 * t
    return np.float32([[x0, y0], [x0 + w, y0], [x0 + w, y0 + arm], [x0 + w - t, y0 + arm], [x0 + w - t, y0 + t],
                       [x0 + t, y0 + t], [x0 + t, y0 + arm], [x0, y0 + arm]])


def angle_diff(a, b):
    return abs((a - b + 90) % 180 - 90)


class GripTest(unittest.TestCase):
    def test_straight_bar_is_gripped_in_the_middle_across_its_length(self):
        g = grip.choose(bar(200, 100, 200, 8, 30))["grip"]
        self.assertIsNotNone(g)
        self.assertLess(np.hypot(g["x_mm"] - 200, g["y_mm"] - 100), 6)
        self.assertLess(angle_diff(g["angle_deg"], 30), 6)
        self.assertTrue(g["thin"])

    def test_wide_u_is_gripped_at_the_bottom_not_an_arm(self):
        g = grip.choose(u_shape(inner=100))["grip"]   # arms far apart: an arm alone would fit too
        self.assertIsNotNone(g)
        self.assertLess(abs(g["x_mm"] - (100 + 58)), 6)   # middle of the bottom
        self.assertLess(g["y_mm"], 100 + 12)
        self.assertLess(angle_diff(g["angle_deg"], 0), 6)   # along the bottom; fingers close along the arms

    def test_narrow_u_is_gripped_at_the_bottom(self):
        g = grip.choose(u_shape(inner=30))["grip"]   # an arm can't be gripped: a finger would land on the other
        self.assertIsNotNone(g)
        self.assertLess(g["y_mm"], 100 + 12)
        self.assertLess(angle_diff(g["angle_deg"], 0), 6)

    def test_spoon_is_gripped_on_the_handle_not_the_bowl(self):
        handle = bar(100, 100, 130, 8, 0)
        mask = np.zeros((300, 400), np.uint8)
        cv2.fillPoly(mask, [np.int32(np.round(handle))], 1)
        cv2.ellipse(mask, (190, 100), (35, 22), 0, 0, 360, 1, -1)
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        g = grip.choose(contours[0].reshape(-1, 2).astype(np.float32))["grip"]
        self.assertIsNotNone(g)
        self.assertLess(g["x_mm"], 155)   # on the handle (bowl starts at x 155)
        self.assertLessEqual(g["width_mm"], grip.THIN_MM)

    def test_l_shape_is_gripped_on_an_arm_near_the_bend(self):
        pts = np.float32([[100, 100], [220, 100], [220, 108], [108, 108], [108, 220], [100, 220]])
        g = grip.choose(pts)["grip"]
        self.assertIsNotNone(g)
        on_horizontal = abs(g["y_mm"] - 104) < 4 and angle_diff(g["angle_deg"], 0) < 6
        on_vertical = abs(g["x_mm"] - 104) < 4 and angle_diff(g["angle_deg"], 90) < 6
        self.assertTrue(on_horizontal or on_vertical, g)
        self.assertLess(g["offset_mm"], 70)

    def test_too_wide_everywhere_gives_no_grip_and_says_why(self):
        result = grip.choose(bar(200, 200, 90, 80, 10))
        self.assertIsNone(result["grip"])
        self.assertGreater(result["failed"]["fits"], 0)

    def test_short_stub_has_no_section_through_the_finger_width(self):
        result = grip.choose(bar(200, 200, 10, 6, 0))   # shorter than the 18 mm fingers in every direction
        self.assertIsNone(result["grip"])

    def test_gripper_size_comes_from_the_spec(self):
        class Small:
            OPEN_GAP_MM, FINGER_THICK_MM, TOOL_WIDTH_MM = 30.0, 10.0, 18.0
        self.assertIsNotNone(grip.choose(bar(200, 200, 100, 20, 0))["grip"])
        self.assertIsNone(grip.choose(bar(200, 200, 100, 20, 0), Small)["grip"])   # 20 > 30 - 2 * 8


if __name__ == "__main__":
    unittest.main()


class OthersTest(unittest.TestCase):
    def test_a_stone_beside_the_middle_moves_the_grip_along_the_piece(self):
        piece = bar(200, 100, 200, 8, 0)               # along x, middle at x 200
        stone = bar(200, 125, 30, 30, 0)               # right beside the middle, 6 mm off the piece
        free = grip.choose(piece)["grip"]
        result = grip.choose(piece, obstacles=[stone])
        g = result["grip"]
        self.assertLess(abs(free["x_mm"] - 200), 6)
        self.assertIsNotNone(g)
        # The open outline reaches 9 + 5 mm along the piece: the grip must stay that far from the stone.
        self.assertGreater(abs(g["x_mm"] - 200), 15 + 9 + 5 - 1)
        self.assertGreater(result["failed"]["others"], 0)

    def test_stones_all_along_leave_no_grip(self):
        piece = bar(200, 100, 120, 8, 0)
        stones = [bar(200, 120, 160, 20, 0), bar(200, 80, 160, 20, 0)]
        self.assertIsNone(grip.choose(piece, obstacles=stones)["grip"])

    def test_far_objects_change_nothing(self):
        piece = bar(200, 100, 200, 8, 30)
        far = bar(200, 300, 40, 40, 0)
        self.assertEqual(grip.choose(piece)["grip"], grip.choose(piece, obstacles=[far])["grip"])


class HeavySideTest(unittest.TestCase):
    def test_spoon_wide_bowl_beats_thin_handle(self):
        # Spoon along +x: thin handle on left (x 100..200, 10 mm wide), wide bowl on right (x 200..260, 44 mm wide)
        poly = np.array([
            [100, 195], [200, 195], [200, 178], [260, 178],
            [260, 222], [200, 222], [200, 205], [100, 205],
        ], dtype=np.float32)
        g = grip.choose(poly)["grip"]
        self.assertIsNotNone(g)
        a = np.radians(g["angle_deg"])
        # Vector heavy_side * (cos a, sin a) MUST point toward +x (the wide bowl)!
        self.assertGreater(g["heavy_side"] * np.cos(a), 0.7)

    def test_off_center_bar_points_toward_longer_end(self):
        # Uniform bar along +x (x 100..300), obstacle forces grip onto the left half -> +x side is heavier
        piece = bar(200, 100, 200, 10, 0)
        stone = bar(230, 124, 90, 26, 0)
        g = grip.choose(piece, obstacles=[stone])["grip"]
        self.assertIsNotNone(g)
        self.assertLess(g["x_mm"], 180.0)
        a = np.radians(g["angle_deg"])
        self.assertGreater(g["heavy_side"] * np.cos(a), 0.7)

    def test_symmetric_bar_gripped_at_center_is_zero(self):
        piece = bar(200, 100, 140, 10, 0)
        g = grip.choose(piece)["grip"]
        self.assertIsNotNone(g)
        self.assertEqual(g["heavy_side"], 0)
