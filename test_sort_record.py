import json
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

import sort_record


class SortRecordTest(unittest.TestCase):
    def test_records_raw_view_frames_events_and_meta(self):
        with tempfile.TemporaryDirectory() as d:
            rec = sort_record.SortRecorder(base_dir=Path(d), fps=5.0)
            st = rec.start({"model_id": "test-model", "confidence": 0.4})
            self.assertTrue(st["recording"])
            raw = np.full((200, 320, 3), 40, np.uint8)
            view = np.full((100, 160, 3), 80, np.uint8)
            for i in range(4):
                rec.add_frame(raw, view, {
                    "t": 1000.0 + i * 0.2,
                    "detections": [{"x": 50.0, "y": 40.0, "width": 20.0, "height": 10.0, "confidence": 0.9, "class": "metal"}],
                    "picks": [{"id": 1, "angle_deg": 35.0, "area_mm2": 1200.0}],
                })
            rec.add_event({"type": "picked", "id": 1, "angle_deg": 35.0, "w_deg": -35.0})
            rec.add_event({"type": "dropped", "drop_xyz": [-100.0, 280.0, -790.0], "took_s": 0.28})
            end = rec.stop()
            self.assertFalse(end["recording"])
            self.assertEqual(end["frames"], 4)
            self.assertEqual(end["events"], 2)
            out = Path(end["folder"])
            self.assertTrue((out / "raw.mp4").stat().st_size > 0)
            self.assertTrue((out / "view.mp4").stat().st_size > 0)
            frames = [json.loads(line) for line in (out / "frames.jsonl").read_text().splitlines()]
            events = [json.loads(line) for line in (out / "robot_events.jsonl").read_text().splitlines()]
            meta = json.loads((out / "meta.json").read_text())
            self.assertEqual(len(frames), 4)
            self.assertEqual(len(events), 2)
            self.assertEqual(meta["frames"], 4)
            self.assertEqual(meta["events"], 2)
            cap = cv2.VideoCapture(str(out / "raw.mp4"))
            ok, img = cap.read()
            cap.release()
            self.assertTrue(ok)
            self.assertEqual(img.shape[:2], (200, 320))


if __name__ == "__main__":
    unittest.main()
