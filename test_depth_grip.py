"""Unit tests for depth_grip.DepthHeightMap, local_height_grid, and depth-guided grip.choose."""

import json
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

import depth_grip
import grip


def bar(cx, cy, length, width, angle_deg):
    return cv2.boxPoints(((cx, cy), (length, width), angle_deg))


def flat_grid(shape, stones=()):
    """Create a 1 mm height grid (0 mm belt) with circular/rectangular stones:
    each stone is ('circle', cx, cy, radius, height_mm) or ('rect', x0, y0, x1, y1, height_mm)."""
    h = np.zeros(shape, dtype=np.float32)
    yy, xx = np.ogrid[:shape[0], :shape[1]]
    for st in stones:
        if st[0] == "circle":
            _, cx, cy, r, z = st
            h[(xx - cx) ** 2 + (yy - cy) ** 2 <= r * r] = z
        elif st[0] == "rect":
            _, x0, y0, x1, y1, z = st
            h[max(0, y0):min(shape[0], y1), max(0, x0):min(shape[1], x1)] = z
    return h


class DepthHeightMapTest(unittest.TestCase):
    def test_plane_and_bowl_height_conversion_on_dark_belt(self):
        # Camera 613 mm above a flat dark belt (no blue pixels needed!)
        cam = {"fx": 640.0, "fy": 640.0, "cx": 640.0, "cy": 400.0, "dist": [0.0] * 8, "width": 1280, "height": 800}
        n = [0.0, 0.0, -1.0]
        p0 = [0.0, 0.0, 613.0]
        hmap = depth_grip.DepthHeightMap(n, p0, cam, bowl=None, view_size=(640, 400), source="dark-ref")
        # Full-res 1280x800 depth frame: belt at 613 mm, one 28 mm stone in the middle, one depth hole (0)
        depth = np.full((800, 1280), 613.0, dtype=np.float32)
        depth[360:440, 600:680] = 613.0 - 28.0
        depth[100:120, 100:120] = 0.0
        h = hmap.height_mm(depth)
        self.assertEqual(h.shape, (400, 640))
        self.assertAlmostEqual(float(h[10, 10]), 0.0, places=2)
        self.assertAlmostEqual(float(h[200, 320]), 28.0, places=2)
        self.assertTrue(np.isnan(h[55, 55]))

    def test_from_reference_loads_ref_and_camera_json(self):
        cam = {"fx": 640.0, "fy": 640.0, "cx": 640.0, "cy": 400.0, "dist": [0.0] * 8}
        with tempfile.TemporaryDirectory() as d:
            ref = Path(d) / "2026-11-30_13-01-05"
            ref.mkdir()
            (ref / "ref.json").write_text(json.dumps({"n": [0.0, 0.0, -1.0], "p0": [0.0, 0.0, 600.0]}))
            (ref / "camera.json").write_text(json.dumps(cam))
            hm = depth_grip.DepthHeightMap.from_reference(ref, view_size=(640, 400))
            self.assertIsNotNone(hm)
            self.assertEqual(hm.source, "2026-11-30_13-01-05")
            out = hm.height_mm(np.full((400, 640), 580.0, np.float32))
            self.assertAlmostEqual(float(np.nanmedian(out)), 20.0, places=2)


class DepthGuidedGripTest(unittest.TestCase):
    def test_stone_beside_middle_shifts_grip_to_clear_section(self):
        # 200 mm straight bar along x at (x=200, y=150), 8 mm thick.
        # Open fingertips land at y = 150 +- 38.5 mm (111.5 and 188.5).
        piece = bar(200, 150, 200, 8, 0)
        free = grip.choose(piece)["grip"]
        self.assertLess(abs(free["x_mm"] - 200), 6)

        # Build a view-space height map with simple 2 mm/px homography (view 640x400 -> 1280x800 mm)
        H = np.array([[2.0, 0.0, 0.0], [0.0, 2.0, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
        hmap = np.zeros((400, 640), dtype=np.float32)
        # Put a 25 mm tall stone right where the upper finger would land at x=180..220, y=175..210 mm
        hmap[88:106, 90:111] = 25.0

        res = grip.choose(piece, height_map=hmap, H_view_to_mm=H)
        g = res["grip"]
        self.assertIsNotNone(g)
        self.assertTrue(g["depth_used"])
        self.assertEqual(g["depth_kind"], "clean")
        self.assertLess(g["land_max_mm"], grip.STONE_BLOCK_MM)
        # Grip must move along the bar well clear of x=180..220 (plus half_w + STONE_CLEAR_MM)
        self.assertGreater(abs(g["x_mm"] - 200), 25)
        self.assertGreaterEqual(g["max_stone_mm"], 20.0)

    def test_clean_section_beats_mixed_section_with_gravel_between_jaws(self):
        piece = bar(200, 150, 200, 8, 0)
        H = np.array([[2.0, 0.0, 0.0], [0.0, 2.0, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
        hmap = np.zeros((400, 640), dtype=np.float32)
        # Small 12 mm pebble sitting between the jaws near the middle (x=190..210, y=160..172 mm)
        hmap[80:87, 95:106] = 12.0
        res = grip.choose(piece, height_map=hmap, H_view_to_mm=H)
        g = res["grip"]
        self.assertIsNotNone(g)
        self.assertEqual(g["depth_kind"], "clean")
        self.assertGreater(abs(g["x_mm"] - 200), 15)

    def test_surrounded_by_stones_picks_lowest_gravel_pocket(self):
        # Stones everywhere along the bar: 28 mm rocks on the left/middle (x < 225), 9 mm small gravel on the right (x >= 225).
        # Should NOT give up — must pick the 9 mm gravel side!
        piece = bar(200, 150, 200, 8, 0)
        H = np.array([[2.0, 0.0, 0.0], [0.0, 2.0, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
        hmap = np.zeros((400, 640), dtype=np.float32)
        # Landing bands at y = 100..130 mm (rows 50..65) and y = 170..205 mm (rows 85..103)
        hmap[50:66, 40:113] = 28.0
        hmap[85:104, 40:113] = 28.0
        hmap[50:66, 113:165] = 9.0
        hmap[85:104, 113:165] = 9.0
        res = grip.choose(piece, height_map=hmap, H_view_to_mm=H)
        g = res["grip"]
        self.assertIsNotNone(g)
        self.assertEqual(g["depth_kind"], "low-stone")
        self.assertAlmostEqual(g["land_max_mm"], 9.0, delta=0.5)
        self.assertGreater(g["x_mm"], 235.0)   # cleanly on the low-gravel right end!

    def test_prefers_jitter_buffer_away_from_tall_stone_and_away_from_tip(self):
        # 200 mm rod (x=100..300), tall 28 mm stone right at middle x=175..225 -> grip should move well past
        # the stone's 16 mm jitter buffer without hugging the very tip at x=300.
        piece = bar(200, 150, 200, 8, 0)
        H = np.eye(3, dtype=np.float64)
        hmap = np.zeros((300, 400), dtype=np.float32)
        hmap[100:130, 175:225] = 28.0
        hmap[170:200, 175:225] = 28.0
        g = grip.choose(piece, height_map=hmap, H_view_to_mm=H)["grip"]
        self.assertIsNotNone(g)
        self.assertEqual(g["depth_kind"], "clean")
        # At least ~18 mm clear of stone edge (225) AND at least ~20 mm inward from rod tip (300 or 100)
        clear_of_stone = abs(g["x_mm"] - 200) >= 40.0
        inward_from_tip = min(abs(g["x_mm"] - 100.0), abs(300.0 - g["x_mm"])) >= 20.0
        self.assertTrue(clear_of_stone and inward_from_tip, g)

    def test_extreme_boulders_everywhere_still_protects_gripper(self):
        piece = bar(200, 150, 100, 8, 0)
        H = np.array([[2.0, 0.0, 0.0], [0.0, 2.0, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
        hmap = np.full((400, 640), 45.0, dtype=np.float32)   # 45 mm boulders everywhere (> STONE_HARD_MM)
        res = grip.choose(piece, height_map=hmap, H_view_to_mm=H)
        self.assertIsNone(res["grip"])
        self.assertGreater(res["failed"]["stones"], 0)

    def test_missing_depth_falls_back_gracefully_to_2d(self):
        piece = bar(200, 150, 180, 8, 25)
        H = np.array([[2.0, 0.0, 0.0], [0.0, 2.0, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
        hmap = np.full((400, 640), np.nan, dtype=np.float32)
        g2d = grip.choose(piece)["grip"]
        gfb = grip.choose(piece, height_map=hmap, H_view_to_mm=H)["grip"]
        self.assertEqual(g2d, gfb)


if __name__ == "__main__":
    unittest.main()
