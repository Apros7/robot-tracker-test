import json
import subprocess
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

import belt_tracker
import pick_record
import pick_review

K = 3.2                       # camera px per view px, as live.py at 2048x1536
BOX = (320, 160, 1120, 1440)  # the detector's crop in camera px


def frame_info(track_id=7, grip=True):
    """A seen, trusted track at belt (300, 100) and its plan, shaped like belt_tracker.annotate's info."""
    track = {"id": track_id, "seen": True, "x_mm": 300.0, "y_mm": 100.0, "points": [{"x_mm": 300.0, "y_mm": 100.0}]}
    plan = {"t_pick": 5.0, "y_mm": 100.0, "grip_status": "pending", "conf": 0.8, "detections": 6}
    if grip:
        track["grip"] = {"dx_mm": 10.0, "dy_mm": -4.0, "angle_deg": 20.0, "width_mm": 12.0, "thin": True}
        plan["grip_status"] = "ok"
    return {"tracks": [track], "plan": {track_id: plan}}


def detection_at(x_mm, y_mm):
    """A small square outline (view px) around a belt point."""
    c = belt_tracker.to_pixels(np.float32([[x_mm, y_mm]]))[0]
    poly = np.float32([[-8, -8], [8, -8], [8, 8], [-8, 8]]) + c
    return {"x": float(c[0]), "y": float(c[1]), "width": 16.0, "height": 16.0, "confidence": 0.8, "polygon": poly}


class RecorderTest(unittest.TestCase):
    def setUp(self):
        belt_tracker.set_calibration(np.float32([[100, 50], [500, 50], [500, 450], [100, 450]]),
                                     np.float32([[0, 0], [0, 300], [300, 300], [300, 0]]))
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name) / "run"
        self.frame = np.full((1536, 2048, 3), 90, np.uint8)

    def tearDown(self):
        self.tmp.cleanup()

    def test_frames_with_detections_are_saved_drawn_and_raw_with_the_grip(self):
        rec = pick_record.Recorder(self.dir)
        rec.add(self.frame, BOX, K, [], frame_info(), 1.0)                         # empty: not kept
        rec.add(self.frame, BOX, K, [detection_at(300, 100)], frame_info(grip=False), 1.2)
        rec.add(self.frame, BOX, K, [detection_at(300, 100)], frame_info(), 1.4)
        rec.flush()
        index = json.loads((self.dir / "index.json").read_text())
        self.assertEqual([f["frame"] for f in index["frames"]], [1, 2])
        raw = cv2.imread(str(self.dir / "raw" / "000002.jpg"))
        self.assertEqual(raw.shape[:2], (BOX[3] - BOX[1], BOX[2] - BOX[0]))      # full resolution
        drawn = cv2.imread(str(self.dir / "000002.jpg"))
        self.assertEqual(drawn.shape[:2], ((BOX[3] - BOX[1]) // pick_record.DOWN, (BOX[2] - BOX[0]) // pick_record.DOWN))
        track = index["tracks"]["7"]
        self.assertEqual(track["frames"], [1, 2])
        self.assertEqual(track["grip_status"], "ok")
        self.assertEqual(track["grip"]["x_mm"], 310.0)    # centre + dx
        self.assertEqual(track["grip"]["y_mm"], 96.0)
        self.assertIsNone(index["frames"][0]["tracks"][0]["grip"])
        self.assertEqual(index["frames"][1]["tracks"][0]["centre_mm"], [300.0, 100.0])

    def test_image_pixels_map_to_the_same_belt_mm_as_the_tracker(self):
        H = np.array(pick_record.image_to_mm(BOX, K))
        for mm in ([300.0, 100.0], [120.0, 210.0]):
            view = belt_tracker.to_pixels(np.float32([mm]))[0]
            img = (view * K - BOX[:2]) / pick_record.DOWN
            p = H @ [img[0], img[1], 1.0]
            np.testing.assert_allclose(p[:2] / p[2], mm, atol=0.01)


class ReviewTest(unittest.TestCase):
    LOG = ("Waiting for cutlery. Ctrl-C stops.\n"
           "id 7: y 96 mm, angle +20 -> W-12, ...\n"
           "  to hover over belt x 600: estimated 0.40 s, took 0.42 s\n"
           "  to drop-off X0 Y220 Z-775 took 0.80 s, opened there\n"
           "Waiting for cutlery. Ctrl-C stops.\n"
           "id 9: no grip point (no section fits between the fingers), skipped\n")

    def test_log_lines_are_grouped_by_id(self):
        log = pick_review.parse_log(self.LOG)
        self.assertEqual(sorted(log), [7, 9])
        self.assertEqual(len(log[7]), 3)
        self.assertTrue(log[7][2].startswith("to drop-off"))
        self.assertEqual(len(log[9]), 1)

    def test_cards_hold_each_tracks_frames_and_skip_untrusted_unlogged_ones(self):
        index = {"frames": [{"frame": 1, "image": "000001.jpg", "to_mm": [1, 0, 0, 0, 1, 0, 0, 0, 1],
                             "tracks": [{"id": 7, "centre_mm": [300, 100], "grip": None},
                                        {"id": 8, "centre_mm": [50, 50], "grip": None}]}],
                 "tracks": {"7": {"frames": [1], "grip_status": "ok", "grip": {"x_mm": 310}},
                            "8": {"frames": [1]}, "9": {"frames": [1]}}}
        cards = pick_review.cards(index, pick_review.parse_log(self.LOG))
        self.assertEqual([c["id"] for c in cards], [7, 9])   # 8: never trusted and not in the log
        self.assertEqual(cards[0]["frames"][0]["centre_mm"], [300, 100])
        self.assertEqual(len(cards[0]["log"]), 3)

    def test_page_renders_a_recorded_run(self):
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp)
            (run / "index.json").write_text(json.dumps({"frames": [], "tracks": {}}))
            html = pick_review.page(run, None)
            self.assertIn("const CARDS = []", html)
            self.assertNotIn("%%", html)

    def test_two_finger_clicks_give_the_grip_angle_of_grip_choose(self):
        """The page's JS: fingers closing along belt y (across the belt) = a grip on a section lying along x, angle 0."""
        script = pick_review.PAGE.split("<script>")[1].split("function summary")[0]
        script = script.replace("%%CARDS%%", "[]").replace("%%MARKS%%", "{}").replace(
            'const status = document.getElementById("status");', "")
        js = script + """
const fr = {frame: 3, to_mm: [1,0,0, 0,1,0, 0,0,1], centre_mm: [100, 50], grip: {x_mm: 104, y_mm: 50}};
console.log(JSON.stringify([better(null, fr, [[110, 40], [110, 60]]), better(null, fr, [[90, 50], [110, 50]]),
                            better(null, fr, [[100, 40], [110, 50]])]));"""
        out = json.loads(subprocess.run(["node", "-e", js], capture_output=True, text=True, check=True).stdout)
        self.assertEqual(out[0]["angle_deg"], 0)
        self.assertEqual(out[0]["centre_mm"], [110, 50])
        self.assertEqual(out[0]["offset_mm"], [10, 0])
        self.assertEqual(out[0]["from_grip_mm"], [6, 0])
        self.assertEqual(abs(out[1]["angle_deg"]), 90)      # closing along the belt: section across it
        self.assertEqual(out[2]["angle_deg"], -45)


if __name__ == "__main__":
    unittest.main()
