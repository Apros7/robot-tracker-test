import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

import frame_record
import roboflow_upload


def setUpModule():
    # The rig's own upload_target.json must not change what these tests upload.
    patcher = mock.patch.object(roboflow_upload, "TARGET", Path(tempfile.mkdtemp()) / "none.json")
    patcher.start()
    unittest.addModuleCleanup(patcher.stop)


def wait_written(folder, n, timeout=5.0):
    end = time.time() + timeout
    while time.time() < end and len(list(folder.glob("*.jpg"))) < n:
        time.sleep(0.02)
    return sorted(folder.glob("*.jpg"))


class FrameRecorderTest(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.rec = frame_record.FrameRecorder(self.tmp, interval_s=0.5, min_free_gb=0, mount=None)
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
        rec = frame_record.FrameRecorder(self.tmp, min_free_gb=1e9, mount=None)
        status = rec.start()
        self.assertFalse(status["recording"])
        self.assertIn("nearly full", status["message"])

    def test_refuses_to_start_without_the_usb_drive(self):
        out = self.tmp / "not_mounted" / "recordings"
        rec = frame_record.FrameRecorder(out, min_free_gb=0, mount=self.tmp / "not_mounted")
        status = rec.start()
        self.assertFalse(status["recording"])
        self.assertIn("USB drive not plugged in", status["message"])
        self.assertFalse(out.exists())   # nothing written to the Jetson's own disk
        self.assertEqual(status["free_gb"], 0.0)

    def test_records_on_the_usb_drive_by_default(self):
        self.assertEqual(frame_record.OUT_DIR, frame_record.USB_MOUNT / "recordings")
        self.assertEqual(frame_record.FrameRecorder().mount, frame_record.USB_MOUNT)

    def test_stops_when_the_drive_is_pulled(self):
        self.rec.start()
        self.rec.mount = self.tmp / "gone"
        for i in range(20):
            self.rec.offer(self.frame, 100.0 + i)
        status = self.rec.status()
        self.assertFalse(status["recording"])
        self.assertIn("USB drive removed", status["message"])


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
            if Path(path).name.endswith("_000001.jpg") and len(calls) <= 3:
                raise RuntimeError("network down")

        env = {"ROBOFLOW_UPLOAD_API_KEY": "k", "ROBOFLOW_UPLOAD_PROJECT": "ws/proj"}
        with mock.patch.object(roboflow_upload.frame_record, "OUT_DIR", tmp), \
                mock.patch.object(roboflow_upload, "recording_now", return_value=None), \
                mock.patch.object(roboflow_upload, "RETRIES", 1), \
                mock.patch.dict("os.environ", env), mock.patch("sys.argv", ["x"]), \
                mock.patch("roboflow.adapters.rfapi.upload_image", fake_upload):
            self.assertEqual(roboflow_upload.main(), 1)
            self.assertEqual(sorted((folder / "uploaded.txt").read_text().split()),
                             [f"{folder.name}_000000.jpg", f"{folder.name}_000002.jpg"])
            self.assertEqual(roboflow_upload.main(), 0)
        archived = folder.parent / "uploaded" / folder.name
        self.assertEqual(sorted((archived / "uploaded.txt").read_text().split()),
                         [f"{folder.name}_{i:06d}.jpg" for i in range(3)])
        self.assertEqual(calls[-1], ("proj", f"{folder.name}_000001.jpg", folder.name))

    def test_uploads_overlap_and_progress_counts_one_by_one(self):
        import io, threading, contextlib
        tmp = Path(tempfile.mkdtemp())
        folder = tmp / "frames_2026-11-27_10-00-00"
        folder.mkdir()
        for i in range(20):
            (folder / f"{folder.name}_{i:06d}.jpg").write_bytes(b"x")
        lock, now, peak = threading.Lock(), [0], [0]

        def slow_upload(key, project, path, batch_name, split):
            with lock:
                now[0] += 1
                peak[0] = max(peak[0], now[0])
            time.sleep(0.05)
            with lock:
                now[0] -= 1

        out = io.StringIO()
        with mock.patch("roboflow.adapters.rfapi.upload_image", slow_upload), contextlib.redirect_stdout(out):
            done, failed = roboflow_upload.upload_all("k", "p", roboflow_upload.pending(tmp), 20, workers=5)
        self.assertEqual((done, failed, peak[0]), (20, None, 5))
        self.assertEqual([l for l in out.getvalue().split("\n") if l.startswith("PROGRESS")],
                         [f"PROGRESS {i} 20" for i in range(1, 21)])
        self.assertEqual(len(set((folder / "uploaded.txt").read_text().split())), 20)



class TargetTest(unittest.TestCase):
    def test_target_overrides_the_project_and_skips_older_pictures(self):
        tmp = Path(tempfile.mkdtemp())
        folder = tmp / "frames_2026-11-27_10-00-00"
        folder.mkdir()
        for i, mtime in enumerate((1000, 2000, 3000)):
            p = folder / f"{folder.name}_{i:06d}.jpg"
            p.write_bytes(b"x")
            import os
            os.utime(p, (mtime, mtime))
        target = tmp / "upload_target.json"
        target.write_text('{"project": "ws/newproj", "since": 2000}')
        calls = []

        def fake_upload(key, project, path, batch_name, split):
            calls.append((project, Path(path).name))

        env = {"ROBOFLOW_UPLOAD_API_KEY": "k", "ROBOFLOW_UPLOAD_PROJECT": "oldproj"}
        with mock.patch.object(roboflow_upload.frame_record, "OUT_DIR", tmp), \
                mock.patch.object(roboflow_upload, "TARGET", target), \
                mock.patch.object(roboflow_upload, "recording_now", return_value=None), \
                mock.patch.dict("os.environ", env), mock.patch("sys.argv", ["x"]), \
                mock.patch("roboflow.adapters.rfapi.upload_image", fake_upload):
            self.assertEqual(roboflow_upload.main(), 0)
        self.assertEqual(sorted(calls), [("newproj", f"{folder.name}_000001.jpg"), ("newproj", f"{folder.name}_000002.jpg")])

    def test_without_a_target_file_nothing_changes(self):
        self.assertEqual(roboflow_upload.load_target(Path(tempfile.mkdtemp()) / "none.json"), (None, None))

    def test_a_broken_target_file_stops_the_upload(self):
        tmp = Path(tempfile.mkdtemp())
        bad = tmp / "upload_target.json"
        bad.write_text("{not json")
        with mock.patch.object(roboflow_upload, "TARGET", bad), mock.patch("sys.argv", ["x"]), \
                mock.patch.dict("os.environ", {"ROBOFLOW_UPLOAD_API_KEY": "k", "ROBOFLOW_UPLOAD_PROJECT": "p"}):
            self.assertEqual(roboflow_upload.main(), 1)



class ArchiveAndSummaryTest(unittest.TestCase):
    def test_second_recording_same_second_gets_unique_folder(self):
        tmp = Path(tempfile.mkdtemp())
        rec = frame_record.FrameRecorder(tmp, interval_s=0.5, min_free_gb=0, mount=None)
        with mock.patch("frame_record.time.strftime", return_value="2026-11-30_12-00-00"):
            f1 = rec.start()["folder"]
            rec.stop()
            f2 = rec.start()["folder"]
            rec.stop()
        self.assertEqual((f1, f2), ("frames_2026-11-30_12-00-00", "frames_2026-11-30_12-00-00_2"))

    def test_pending_summary_counts_mb_and_archive_moves_completed_only(self):
        root_tmp = Path(tempfile.mkdtemp())
        out_dir = root_tmp / "recordings"
        done_f = out_dir / "frames_2026-11-30_10-00-00"
        part_f = out_dir / "frames_2026-11-30_11-00-00"
        done_f.mkdir(parents=True); part_f.mkdir(parents=True)
        (done_f / "a.jpg").write_bytes(b"x" * 500_000)
        (done_f / roboflow_upload.UPLOADED).write_text("a.jpg\n")
        (part_f / "b.jpg").write_bytes(b"y" * 1_500_000)
        (part_f / "c.jpg").write_bytes(b"z" * 500_000)
        (part_f / roboflow_upload.UPLOADED).write_text("b.jpg\n")

        s = roboflow_upload.pending_summary(out_dir=out_dir)
        self.assertEqual((s["files"], s["folders"], s["mb"]), (1, 1, 0.5))

        moved = roboflow_upload.archive_completed(out_dir=out_dir)
        self.assertEqual(moved, [done_f.name])
        self.assertFalse(done_f.exists())
        self.assertTrue((root_tmp / "uploaded" / done_f.name / "a.jpg").exists())
        self.assertTrue(part_f.exists())


if __name__ == "__main__":
    unittest.main()
