import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

import frame_record
import roboflow_upload


def wait_written(folder, n, timeout=5.0):
    end = time.time() + timeout
    while time.time() < end and len(list(folder.glob("*.jpg"))) < n:
        time.sleep(0.02)
    return sorted(folder.glob("*.jpg"))


class FrameRecorderTest(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.rec = frame_record.FrameRecorder(self.tmp, interval_s=0.5, min_free_gb=0)
        self.frame = np.zeros((8, 8, 3), np.uint8)

    def test_nothing_saved_before_start(self):
        self.rec.offer(self.frame, 100.0)
        self.assertEqual(list(self.tmp.iterdir()), [])

    def test_keeps_one_frame_per_interval_with_unique_names(self):
        folder = self.tmp / self.rec.start()["folder"]
        for t in (100.0, 100.2, 100.4, 100.5, 100.9, 101.0):
            self.rec.offer(self.frame, t)
        files = wait_written(folder, 3)
        self.assertEqual([f.name for f in files], [f"{folder.name}_{i:06d}.jpg" for i in range(3)])
        status = self.rec.stop()
        self.assertFalse(status["recording"])
        self.assertEqual((status["saved"], status["folder"]), (3, folder.name))
        self.rec.offer(self.frame, 200.0)
        self.assertEqual(len(wait_written(folder, 4, timeout=0.3)), 3)

    def test_saves_only_the_crop_scaled_to_the_full_frame(self):
        import cv2, json
        frame = np.zeros((80, 160, 3), np.uint8)
        frame[20:60, 40:120] = 255   # view crop [20, 10, 60, 30] at scale 2
        folder = self.tmp / self.rec.start([20, 10, 60, 30])["folder"]
        self.assertEqual(json.loads((folder / "crop.json").read_text()), {"crop_view_px": [20, 10, 60, 30]})
        self.assertEqual(self.rec.status()["crop"], [20, 10, 60, 30])
        self.rec.offer(frame, 100.0, 2.0)
        (path,) = wait_written(folder, 1)
        time.sleep(0.1)
        picture = cv2.imread(str(path))
        self.assertEqual(picture.shape[:2], (40, 80))
        self.assertGreater(picture.min(), 200)

    def test_cut_keeps_the_crop_inside_the_frame(self):
        frame = np.zeros((40, 60, 3), np.uint8)
        self.assertEqual(frame_record.cut(frame, [-5, 10, 100, 30]).shape[:2], (20, 60))
        self.assertIs(frame_record.cut(frame, None), frame)

    def test_refuses_to_start_on_a_full_disk(self):
        rec = frame_record.FrameRecorder(self.tmp, min_free_gb=1e9)
        status = rec.start()
        self.assertFalse(status["recording"])
        self.assertIn("Disk nearly full", status["message"])


class PendingTest(unittest.TestCase):
    def test_lists_only_pictures_not_in_uploaded_txt_and_skips_the_live_folder(self):
        tmp = Path(tempfile.mkdtemp())
        a, b, c = (tmp / f"frames_2026-11-26_1{i}-00-00" for i in range(3))
        for folder in (a, b, c):
            folder.mkdir()
            for i in range(3):
                (folder / f"{folder.name}_{i:06d}.jpg").write_bytes(b"x")
        (a / roboflow_upload.UPLOADED).write_text("".join(f"{a.name}_{i:06d}.jpg\n" for i in range(3)))
        (b / roboflow_upload.UPLOADED).write_text(f"{b.name}_000000.jpg\n")
        todo = roboflow_upload.pending(tmp, skip=c.name)
        self.assertEqual([(f.name, [p.name for p in files]) for f, files in todo],
                         [(b.name, [f"{b.name}_000001.jpg", f"{b.name}_000002.jpg"])])

    def test_upload_marks_each_picture_and_continues_after_a_failure(self):
        tmp = Path(tempfile.mkdtemp())
        folder = tmp / "frames_2026-11-26_10-00-00"
        folder.mkdir()
        for i in range(3):
            (folder / f"{folder.name}_{i:06d}.jpg").write_bytes(b"x")
        calls = []

        def fake_upload(key, project, path, batch_name, split):
            calls.append((project, Path(path).name, batch_name))
            if len(calls) == 2:
                raise RuntimeError("network down")

        env = {"ROBOFLOW_UPLOAD_API_KEY": "k", "ROBOFLOW_UPLOAD_PROJECT": "ws/proj"}
        with mock.patch.object(roboflow_upload.frame_record, "OUT_DIR", tmp), \
                mock.patch.object(roboflow_upload, "recording_now", return_value=None), \
                mock.patch.object(roboflow_upload, "RETRIES", 1), \
                mock.patch.dict("os.environ", env), mock.patch("sys.argv", ["x"]), \
                mock.patch("roboflow.adapters.rfapi.upload_image", fake_upload):
            self.assertEqual(roboflow_upload.main(), 1)
            self.assertEqual((folder / "uploaded.txt").read_text().split(), [f"{folder.name}_000000.jpg"])
            self.assertEqual(roboflow_upload.main(), 0)
        self.assertEqual((folder / "uploaded.txt").read_text().split(), [f"{folder.name}_{i:06d}.jpg" for i in range(3)])
        self.assertEqual(calls[0], ("proj", f"{folder.name}_000000.jpg", folder.name))


if __name__ == "__main__":
    unittest.main()
