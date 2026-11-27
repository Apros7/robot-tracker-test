"""Training-picture recorder inside live.py, started and stopped from the touchscreen's admin mode.

live.py's video loop hands every camera frame to `FrameRecorder.offer` (the full-resolution frame as the
camera gives it, after --rotate, before the lens or the crop). While recording, one frame every
INTERVAL_S is written as JPEG (quality JPEG_QUALITY) by a writer thread, so the detector loop never
waits on the disk. Each recording is a folder recordings/frames_YYYY-MM-DD_HH-MM-SS/ with files named
<folder>_NNNNNN.jpg, unique across folders because Roboflow keeps the file name.
Recording stops by itself when the disk has less than MIN_FREE_GB free.
roboflow_upload.py uploads these folders and notes what went up in each folder's uploaded.txt.
"""
from __future__ import annotations

import queue
import shutil
import threading
import time
from pathlib import Path

import cv2

OUT_DIR = Path(__file__).resolve().parent / "recordings"
PREFIX = "frames_"
INTERVAL_S = 0.5     # 2 pictures per second, as grip3d.py record (2026-11-24 training material)
JPEG_QUALITY = 95
MIN_FREE_GB = 1.5    # the Jetson's disk had 5.9 GB free on 2026-11-26
QUEUE_MAX = 20       # frames waiting for the writer; more are dropped (counted)


def free_gb(path: Path) -> float:
    return shutil.disk_usage(path).free / 1e9


class FrameRecorder:
    def __init__(self, out_dir: Path = OUT_DIR, interval_s: float = INTERVAL_S, min_free_gb: float = MIN_FREE_GB):
        self.out_dir, self.interval_s, self.min_free_gb = Path(out_dir), interval_s, min_free_gb
        self.lock = threading.Lock()
        self.folder: Path | None = None
        self.started = self.next_t = 0.0
        self.saved = self.dropped = 0
        self.last: str | None = None   # name of the last finished folder
        self.message = ""
        self.jobs: queue.Queue = queue.Queue(QUEUE_MAX)
        threading.Thread(target=self._write, daemon=True).start()

    def start(self) -> dict:
        with self.lock:
            if self.folder is None:
                self.out_dir.mkdir(parents=True, exist_ok=True)
                if free_gb(self.out_dir) < self.min_free_gb:
                    self.message = f"Disk nearly full ({free_gb(self.out_dir):.1f} GB free): not recording"
                else:
                    name = PREFIX + time.strftime("%Y-%m-%d_%H-%M-%S")
                    self.folder = self.out_dir / name
                    self.folder.mkdir()
                    self.started, self.next_t, self.saved, self.dropped, self.message = time.time(), 0.0, 0, 0, ""
        return self.status()

    def stop(self, message: str = "") -> dict:
        with self.lock:
            if self.folder is not None:
                self.last, self.folder = self.folder.name, None
                self.message = message or f"Saved {self.saved} pictures"
        return self.status()

    def status(self) -> dict:
        with self.lock:
            return {
                "recording": self.folder is not None,
                "folder": self.folder.name if self.folder else self.last,
                "seconds": round(time.time() - self.started, 1) if self.folder else 0.0,
                "saved": self.saved, "dropped": self.dropped, "message": self.message,
                "free_gb": round(free_gb(self.out_dir if self.out_dir.exists() else self.out_dir.parent), 1),
            }

    def offer(self, frame, stamp: float) -> None:
        """Called by live.py for every camera frame (BGR); keeps one per interval_s while recording."""
        with self.lock:
            if self.folder is None or stamp < self.next_t:
                return
            self.next_t = stamp + self.interval_s
            path = self.folder / f"{self.folder.name}_{self.saved + self.dropped:06d}.jpg"
            try:
                self.jobs.put_nowait((path, frame.copy()))
            except queue.Full:
                self.dropped += 1
                return
            self.saved += 1
            check_disk = self.saved % 20 == 0
        if check_disk and free_gb(self.out_dir) < self.min_free_gb:
            self.stop("Disk nearly full: recording stopped")

    def _write(self) -> None:
        while True:
            path, frame = self.jobs.get()
            try:
                cv2.imwrite(str(path), frame, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
            except Exception as e:
                print(f"recording: could not write {path.name}: {e}", flush=True)
