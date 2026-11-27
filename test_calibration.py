import unittest

import cv2
import numpy as np

import belt_tracker
import calibration


def board_image(px_per_mm=4.0, margin=60):
    """A flat, front-on rendering of the printed board."""
    cols, rows = calibration.PATTERN[0] + 1, calibration.PATTERN[1] + 1
    square = int(calibration.SQUARE_MM * px_per_mm)
    image = np.full((rows * square + 2 * margin, cols * square + 2 * margin), 255, np.uint8)
    for r in range(rows):
        for c in range(cols):
            if (r + c) % 2 == 0:
                image[margin + r * square:margin + (r + 1) * square, margin + c * square:margin + (c + 1) * square] = 0
    return image


class CalibrationTest(unittest.TestCase):
    def tearDown(self):
        belt_tracker.set_calibration(
            np.array([[520, 40], [520, 440], [120, 440], [120, 40]], np.float32),
            np.array([[0, 0], [300, 0], [300, 300], [0, 300]], np.float32),
        )

    def test_finds_all_inner_corners_of_the_printed_board(self):
        corners = calibration.find_corners(board_image())
        self.assertIsNotNone(corners)
        self.assertEqual(len(corners), calibration.PATTERN[0] * calibration.PATTERN[1])
        # Neighbouring corners are one square apart: 20 mm at 4 px/mm.
        self.assertAlmostEqual(float(np.linalg.norm(corners[1] - corners[0])), 80.0, delta=1.0)

    def test_lens_calibration_recovers_the_distortion(self):
        size = (640, 480)
        matrix = np.array([[520.0, 0, 320], [0, 520.0, 240], [0, 0, 1]])
        dist = np.array([-0.28, 0.09, 0, 0, 0])
        board = np.hstack([calibration.board_points(1.0), np.zeros((40, 1), np.float32)])
        rng = np.random.default_rng(3)
        views = []
        for _ in range(12):
            rvec = rng.normal(0, 0.35, 3)
            tvec = np.array([rng.uniform(-4, -2), rng.uniform(-3, -1), rng.uniform(9, 13)])
            points, _ = cv2.projectPoints(board, rvec, tvec, matrix, dist)
            views.append(points.reshape(-1, 2).astype(np.float32))
        lens = calibration.calibrate_lens(views, size)
        self.assertLess(lens["rms"], 0.01)
        self.assertAlmostEqual(lens["dist"][0], -0.28, delta=0.02)

    def test_undistorter_keeps_a_given_output_matrix_and_scales_to_the_full_frame(self):
        matrix = [[300.0, 0, 320], [0, 300.0, 200], [0, 0, 1]]
        lens = {"size": [640, 400], "matrix": matrix, "dist": [-0.3, 0.1, 0, 0, 0],
                "new_matrix": [[250.0, 0, 320], [0, 250.0, 200], [0, 0, 1]]}
        view = calibration.Undistorter(lens)
        full = calibration.Undistorter(lens, 3.0)
        self.assertEqual(full.size, (1920, 1200))
        # the same raw point lands on the same output point, 3x larger in the full frame
        raw = np.array([[[500.0, 350.0]]])
        out = cv2.undistortPoints(raw, np.array(matrix), np.array(lens["dist"]), P=np.array(lens["new_matrix"]))[0, 0]
        u, v = int(round(out[0])), int(round(out[1]))
        mx, my = view.maps[0][v, u]
        fx, fy = full.maps[0][3 * v + 1, 3 * u + 1]
        self.assertAlmostEqual(float(mx), 500, delta=1.5)
        self.assertAlmostEqual(float(fx) / 3, 500, delta=1.5)
        self.assertAlmostEqual(float(fy) / 3, float(my), delta=1.5)

    def test_too_few_views_is_refused(self):
        with self.assertRaises(ValueError):
            calibration.calibrate_lens([np.zeros((40, 2), np.float32)] * 3, (640, 480))

    def test_belt_plane_puts_x_along_travel_and_y_from_the_chosen_edge(self):
        # Board seen front-on at 1.5 px/mm, belt running down the image.
        board = calibration.board_points(20.0)
        corners = (board * 1.5 + [100, 50]).astype(np.float32)
        plane = calibration.belt_plane(corners, 20.0, "down", "left", 30.0)
        belt_tracker.set_calibration(plane["pixel_pts"], plane["belt_mm"])
        np.testing.assert_allclose(belt_tracker.travel_direction(), [0, 1], atol=1e-3)
        # Top-left inner corner: start of the board along the belt, one square in from the pattern edge.
        np.testing.assert_allclose(belt_tracker.to_belt_mm([[100, 50]]), [[0, 50]], atol=0.1)
        # 30 px further right is 20 mm further from the left belt edge.
        np.testing.assert_allclose(belt_tracker.to_belt_mm([[130, 50]]), [[0, 70]], atol=0.1)
        # 60 px down is 40 mm downstream.
        np.testing.assert_allclose(belt_tracker.to_belt_mm([[100, 110]]), [[40, 50]], atol=0.1)

    def test_belt_plane_from_the_right_edge_counts_y_leftwards(self):
        board = calibration.board_points(20.0)
        corners = (board * 1.5 + [100, 50]).astype(np.float32)
        plane = calibration.belt_plane(corners, 20.0, "down", "right", 0.0)
        belt_tracker.set_calibration(plane["pixel_pts"], plane["belt_mm"])
        right = belt_tracker.to_belt_mm([[100 + 7 * 30, 50]])[0]
        left = belt_tracker.to_belt_mm([[100, 50]])[0]
        self.assertAlmostEqual(float(right[1]), 20.0, delta=0.1)
        self.assertGreater(float(left[1]), float(right[1]))

    def test_y_side_along_the_belt_is_refused(self):
        corners = (calibration.board_points(20.0) * 1.5 + [100, 50]).astype(np.float32)
        with self.assertRaises(ValueError):
            calibration.belt_plane(corners, 20.0, "down", "top", 0.0)

    def test_printable_board_is_an_a5_pdf(self):
        pdf = calibration.printable_board()
        self.assertTrue(pdf.startswith(b"%PDF"))
        self.assertIn(b"/MediaBox [0 0 595.276 419.528]", pdf)


if __name__ == "__main__":
    unittest.main()
