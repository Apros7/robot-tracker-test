"""Training-picture recorder inside live.py, started and stopped from the touchscreen's admin mode.

live.py's video loop hands every camera frame to `FrameRecorder.offer`: the full-resolution frame the
detector cuts its crop from (after --rotate, undistorted when a lens is set) and the scale from the
page's 640-wide view pixels to it. `start(crop)` takes the recording's rectangle in view pixels
[x1, y1, x2, y2] (the touchscreen confirms or redraws it; None = the whole frame), and every picture is
that rectangle cut from the full-resolution frame. It is written to the folder's crop.json. While
recording, one frame every INTERVAL_S is written as JPEG (quality JPEG_QUALITY) by a writer thread, so
the detector loop never waits on the disk. Each recording is a folder frames_YYYY-MM-DD_HH-MM-SS/ in OUT_DIR
on the USB drive (USB_MOUNT), with files named <folder>_NNNNNN.jpg, unique across folders because Roboflow keeps
the file name. Recording never falls back to the Jetson's own disk: it refuses to start, and stops, when USB_MOUNT
is not a mount point (a missing drive would otherwise leave the pictures on the SD card under /media).
Recording stops by itself when the drive has less than MIN_FREE_GB free. One recording = one folder, however long.
roboflow_upload.py uploads these folders and notes what went up in each folder's uploaded.txt.
"""
from __future__ import annotations

import json
import queue
import shutil
import threading
import time
from pathlib import Path

import cv2

USB_MOUNT = Path("/media/easysort/KINGSTON")   # 256 GB Kingston USB drive, ext4 labelled KINGSTON, mounted by GNOME at login (2026-11-27)
OUT_DIR = USB_MOUNT / "recordings"
PREFIX = "frames_"
INTERVAL_S = 0.5     # 2 pictures per second, as grip3d.py record (2026-11-24 training material)
JPEG_QUALITY = 95
MIN_FREE_GB = 1.5    # on the USB drive
QUEUE_MAX = 20       # frames waiting for the writer; more are dropped (counted)


def free_gb(path: Path) -> float:
    """Free space in GB on the disk holding `path`, 0 when it doesn't exist (drive pulled)."""
    try:
        return shutil.disk_usage(path).free / 1e9
    except OSError:
        return 0.0


def cut(frame, crop, scale: float = 1.0):
    """`crop` (view pixels [x1, y1, x2, y2], None = all) of a frame `scale` times the view's size, kept inside it."""
    if not crop:
        return frame
    h, w = frame.shape[:2]
    x1, y1, x2, y2 = (int(round(v * scale)) for v in crop)
    x1, x2 = sorted((max(0, min(w, x1)), max(0, min(w, x2))))
    y1, y2 = sorted((max(0, min(h, y1)), max(0, min(h, y2))))
    return frame if x2 - x1 < 2 or y2 - y1 < 2 else frame[y1:y2, x1:x2]


class FrameRecorder:
    def __init__(self, out_dir: Path = OUT_DIR, interval_s: float = INTERVAL_S, min_free_gb: float = MIN_FREE_GB,
                 mount: Path | None = USB_MOUNT):
        """`mount`: the drive that must be mounted for recording (None = don't check, for tests)."""
        self.out_dir, self.interval_s, self.min_free_gb = Path(out_dir), interval_s, min_free_gb
        self.mount = mount
        self.lock = threading.Lock()
        self.folder: Path | None = None
        self.started = self.next_t = 0.0
        self.saved = self.dropped = 0
        self.crop: list[int] | None = None   # view pixels, for the recording running now
        self.last: str | None = None   # name of the last finished folder
        self.message = ""
        self.jobs: queue.Queue = queue.Queue(QUEUE_MAX)
        threading.Thread(target=self._write, daemon=True).start()

    def start(self, crop=None) -> dict:
        """Start a recording of `crop` (view pixels [x1, y1, x2, y2], or None for the whole frame)."""
        with self.lock:
            if self.folder is None:
                if not self.drive_ok():
                    self.message = "USB drive not plugged in: not recording"
                    return self._status()
                self.out_dir.mkdir(parents=True, exist_ok=True)
                if free_gb(self.out_dir) < self.min_free_gb:
                    self.message = f"USB drive nearly full ({free_gb(self.out_dir):.1f} GB free): not recording"
                else:
                    base = PREFIX + time.strftime("%Y-%m-%d_%H-%M-%S")
                    cand = self.out_dir / base
                    suffix = 2
                    while cand.exists():
                        cand = self.out_dir / f"{base}_{suffix}"
                        suffix += 1
                    self.folder = cand
                    self.folder.mkdir()
                    self.crop = [int(v) for v in crop] if crop else None
                    (self.folder / "crop.json").write_text(json.dumps({"crop_view_px": self.crop}), encoding="utf-8")
                    self.started, self.next_t, self.saved, self.dropped, self.message = time.time(), 0.0, 0, 0, ""
        return self._status()

    def _active_mount(self) -> Path | None:
        if self.mount is None:
            return None
        if self.mount.is_mount():
            return self.mount
        if self.mount == USB_MOUNT and self.mount.parent.is_dir():
            for cand in sorted(self.mount.parent.glob(self.mount.name + "*")):
                if cand.is_mount():
                    self.mount = cand
                    self.out_dir = cand / "recordings"
                    return cand
        return None

    def drive_ok(self) -> bool:
        return self.mount is None or self._active_mount() is not None

    def stop(self, message: str = "") -> dict:
        with self.lock:
            if self.folder is not None:
                self.last, self.folder = self.folder.name, None
                self.message = message or f"Saved {self.saved} pictures"
        return self.status()

    def status(self) -> dict:
        with self.lock:
            return self._status()

    def _status(self) -> dict:
        return {
            "recording": self.folder is not None,
            "folder": self.folder.name if self.folder else self.last,
            "seconds": round(time.time() - self.started, 1) if self.folder else 0.0,
            "saved": self.saved, "dropped": self.dropped, "message": self.message,
            "crop": self.crop if self.folder else None,
            "free_gb": round(free_gb(self.out_dir if self.out_dir.exists() else self.out_dir.parent), 1),
        }

    def offer(self, frame, stamp: float, scale: float = 1.0) -> None:
        """Called by live.py for every camera frame (BGR, full resolution; `scale` = its width / the view's);
        keeps the recording's crop of one per interval_s while recording."""
        with self.lock:
            if self.folder is None or stamp < self.next_t:
                return
            self.next_t = stamp + self.interval_s
            path = self.folder / f"{self.folder.name}_{self.saved + self.dropped:06d}.jpg"
            try:
                self.jobs.put_nowait((path, cut(frame, self.crop, scale).copy()))
            except queue.Full:
                self.dropped += 1
                return
            self.saved += 1
            check_disk = self.saved % 20 == 0
        if check_disk and not self.drive_ok():
            self.stop("USB drive removed: recording stopped")
        elif check_disk and free_gb(self.out_dir) < self.min_free_gb:
            self.stop("USB drive nearly full: recording stopped")

    def _write(self) -> None:
        while True:
            path, frame = self.jobs.get()
            try:
                if not cv2.imwrite(str(path), frame, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY]):
                    raise OSError("imwrite failed")
            except Exception as e:
                print(f"recording: could not write {path.name}: {e}", flush=True)
