"""grip3d.search on synthetic 1 mm grids, the empty-belt reference, and median_depth. No camera or model needed."""

import unittest

import cv2
import numpy as np

import grip
import grip3d


def grids(block_rows=None):
    """A 6 x 100 mm metal strip along x (rows 140..145) and optionally a tall block over the same columns."""
    metal = np.zeros((300, 300), np.uint8)
    metal[140:146, 100:200] = 1
    occupied = metal.astype(bool).copy()
    if block_rows:
        occupied[block_rows[0]:block_rows[1], 100:200] = True
    return metal, occupied, occupied.copy()


class SearchTest(unittest.TestCase):
    def test_lone_strip_clean_across_it(self):
        metal, occ, blk = grids()
        g, why = grip3d.search(metal, metal, occ, blk, grip.along_middle(metal))
        self.assertEqual(why, "clean")
        self.assertEqual(g["close_deg"], 90)          # fingers close across the strip
        self.assertLessEqual(abs(g["clamp_mm"] - 6), 1)
        self.assertEqual(g["metal_share"], 1.0)
        self.assertLess(g["offset_mm"], 10)           # near the middle along the strip

    def test_block_touching_strip_gives_mixed(self):
        # 30 mm tall block right beside the strip: every clean grip would land a finger on it.
        metal, occ, blk = grids((110, 140))
        g, why = grip3d.search(metal, metal, occ, blk, grip.along_middle(metal))
        self.assertEqual(why, "mixed")
        self.assertLess(g["metal_share"], 0.5)
        self.assertLessEqual(g["clamp_mm"], grip3d.OPEN_MM - 2 * grip3d.MARGIN_MM)

    def test_too_wide_block_no_grip(self):
        # 60 mm block beside the strip: the clamp (66 mm) doesn't fit in the 75 mm opening less margins.
        metal, occ, blk = grids((80, 140))
        g, why = grip3d.search(metal, metal, occ, blk, grip.along_middle(metal))
        self.assertIsNone(g)
        self.assertTrue(why.startswith("no grip"))


CAM = {"fx": 300.0, "fy": 300.0, "cx": 160.0, "cy": 100.0, "dist": [0.0] * 8}


def scene(noise_sd=0.0, seed=0):
    """A 320 x 200 view of a flat belt 400 mm away filling columns 80..239 (blue), floor beside it at 900 mm."""
    rng = np.random.default_rng(seed)
    colour = np.full((200, 320, 3), 200, np.uint8)
    colour[:, 80:240] = (200, 80, 20)   # BGR blue
    depth = np.full((200, 320), 900.0, np.float32)
    depth[:, 80:240] = 400.0
    return colour, depth + rng.normal(0, noise_sd, depth.shape).astype(np.float32)


class ReferenceTest(unittest.TestCase):
    def test_reference_numbers(self):
        import tempfile
        from pathlib import Path
        with tempfile.TemporaryDirectory() as d:
            # A camera bowl: the belt reads up to ~3 mm nearer towards the image corners.
            colour, depth = scene()
            R, _ = grip3d.rays(CAM, depth.shape)
            r2 = R[..., 0] ** 2 + R[..., 1] ** 2
            frames = [depth - 3 * r2 / r2[:, 80:240].max() * (depth < 500)] * 5
            info = grip3d.make_reference(Path(d) / "r", colour, frames, CAM)
            self.assertAlmostEqual(info["distance_mm"], 400, delta=2)
            self.assertGreater(info["off_plane_p1_p99_mm"][1] - info["off_plane_p1_p99_mm"][0], 1.5)
            self.assertLess(info["off_bowl_sd_mm"], 0.2)     # the smooth correction takes the bowl out
            self.assertEqual(info["above_obj_ref_pct"], 0)
            self.assertGreater(info["belt_valid"], 0.99)
            belt = cv2.imread(str(Path(d) / "r" / "belt.png"), cv2.IMREAD_GRAYSCALE) > 0
            self.assertTrue(belt[:, 100].all() and not belt[:, 20].any())

    def test_plan_uses_reference(self):
        import tempfile
        from pathlib import Path
        from unittest import mock
        with tempfile.TemporaryDirectory() as d, mock.patch.object(grip3d, "REFS", Path(d) / "refs"):
            grip3d.make_reference(grip3d.REFS / "r1", scene()[0], [scene()[1]] * 5, CAM)
            colour, depth = scene()
            case = Path(d) / "case"
            grip3d.save_case(case, colour, [depth], CAM)
            self.assertEqual((case / "belt_ref.txt").read_text().strip(), "r1")
            lines = grip3d.plan(case, predict=lambda frame, conf: [], outline=lambda c, preds, h, b, mode: preds)
            self.assertIn("reference r1", lines[0])
            self.assertIn("400 mm away", lines[0])


class PickMaskTest(unittest.TestCase):
    def test_thin_metal_beats_stone_and_belt(self):
        height = np.zeros((50, 50))
        height[:, 30:] = 20.0                 # a stone on the right
        blue = np.ones((50, 50), bool)
        blue[20:25, :] = False                # a wire across, and the stone, aren't blue
        blue[:, 30:] = False
        wire = np.zeros((50, 50), bool)
        wire[20:25, :30] = True
        wire_and_stone = wire.copy()
        wire_and_stone[:, 30:] = True
        box_fill = np.zeros((50, 50), bool)
        box_fill[10:35, :30] = True           # wire plus the belt around it
        tiny = np.zeros((50, 50), bool)
        tiny[0, :5] = True
        tall = height > grip3d.STONE_MM
        masks = np.array([wire_and_stone, box_fill, wire, tiny])
        best, cost = grip3d.pick_mask(masks, [0.9, 0.9, 0.5, 1.0], height, blue, tall)
        self.assertEqual(best, 2)             # the wire alone, despite SAM's lower score
        self.assertEqual(cost[3], 9.0)


class MedianTest(unittest.TestCase):
    def test_zeros_ignored(self):
        a = np.array([[0, 500], [0, 0]], np.float32)
        b = np.array([[0, 502], [510, 0]], np.float32)
        c = np.array([[0, 504], [0, 0]], np.float32)
        m = grip3d.median_depth([a, b, c])
        self.assertEqual(m[0, 0], 0)
        self.assertEqual(m[0, 1], 502)
        self.assertEqual(m[1, 0], 510)


if __name__ == "__main__":
    unittest.main()
