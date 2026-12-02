"""Automatic sort-run recorder: saves raw video, annotated view video, detections, tracks,
planned pickup angles, and robot pick/skip/drop events for offline replay & model testing.

Writes to /media/easysort/KINGSTON/sort_runs/sort_<date>_<time>/ when the KINGSTON USB drive
is mounted (fallback: grip_runs/sort_runs/), with a background writer thread so live.py never blocks:

  raw.mp4             full-resolution undistorted camera frames (replayable with live.py --source raw.mp4)
  view.mp4            annotated view with outlines, track IDs, planned gripper jaws, and pickup angles
  frames.jsonl        per-frame detections, tracks, grips, belt speed, and /pick offers
  robot_events.jsonl  robot decisions: chosen (with size-priority info), picked, dropped, skipped
  meta.json           model, confidence, camera calibration, robot_cal.json snapshot, run counts
"""

from __future__ import annotations

import json
import queue
import shutil
import threading
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent
USB_MOUNT = Path("/media/easysort/KINGSTON")
FALLBACK_DIR = ROOT / "grip_runs" / "sort_runs"
MIN_FREE_GB = 2.0
QUEUE_MAX = 32
VIDEO_FPS = 5.0


def _pick_base_dir() -> Path:
    if USB_MOUNT.is_mount():
        return USB_MOUNT / "sort_runs"
    for p in sorted(Path("/media/easysort").glob("KINGSTON*")):
        if p.is_mount():
            return p / "sort_runs"
    return FALLBACK_DIR


def _free_gb(path: Path) -> float:
    check = path
    while not check.exists() and check != check.parent:
        check = check.parent
    return shutil.disk_usage(check).free / (1024 ** 3)


def _compact_pred(p: dict) -> dict:
    out = {
        "x": round(float(p["x"]), 1),
        "y": round(float(p["y"]), 1),
        "width": round(float(p["width"]), 1),
        "height": round(float(p["height"]), 1),
        "confidence": round(float(p.get("confidence", 0.0)), 3),
        "class": p.get("class") or p.get("class_name") or "",
    }
    poly = p.get("polygon")
    if poly is not None:
        arr = np.asarray(poly, dtype=np.float32).reshape(-1, 2)
        if len(arr) > 40:
            step = max(1, len(arr) // 40)
            arr = arr[::step]
        out["polygon"] = [[round(float(x), 1), round(float(y), 1)] for x, y in arr]
    return out


class SortRecorder:
    """Thread-safe sort-run recorder driven by live.py and belt_pick.py."""

    def __init__(self, base_dir: Path | None = None, fps: float = VIDEO_FPS):
        self._fixed_base = base_dir
        self._fps = float(fps)
        self._lock = threading.Lock()
        self._recording = False
        self._run_dir: Path | None = None
        self._started: float = 0.0
        self._frames = 0
        self._events = 0
        self._dropped = 0
        self._meta: dict = {}
        self._q: queue.Queue | None = None
        self._worker: threading.Thread | None = None
        self._events_fh = None
        self._last_folder: str | None = None
        self._message: str = ""

    @property
    def recording(self) -> bool:
        return self._recording

    def start(self, meta: dict | None = None) -> dict:
        with self._lock:
            if self._recording:
                return self._status_locked()
            base = self._fixed_base or _pick_base_dir()
            free = _free_gb(base)
            if free < MIN_FREE_GB:
                self._message = f"Not recording sort run: only {free:.1f} GB free on {base}"
                return self._status_locked()
            base.mkdir(parents=True, exist_ok=True)
            stamp = time.strftime("%Y-%m-%d_%H-%M-%S")
            run_dir = base / f"sort_{stamp}"
            n = 2
            while run_dir.exists():
                run_dir = base / f"sort_{stamp}_{n}"
                n += 1
            run_dir.mkdir(parents=True, exist_ok=True)

            self._run_dir = run_dir
            self._last_folder = str(run_dir)
            self._started = time.time()
            self._frames = 0
            self._events = 0
            self._dropped = 0
            self._message = f"Recording sort run to {run_dir.name}"
            self._meta = {
                "started": time.strftime("%Y-%m-%d %H:%M:%S"),
                "started_ts": self._started,
                "fps_nominal": self._fps,
                **(meta or {}),
            }
            (run_dir / "meta.json").write_text(json.dumps(self._meta, indent=2), encoding="utf-8")
            self._events_fh = open(run_dir / "robot_events.jsonl", "a", encoding="utf-8")
            self._q = queue.Queue(maxsize=QUEUE_MAX)
            self._recording = True
            self._worker = threading.Thread(target=self._run_writer, args=(run_dir, self._q), daemon=True)
            self._worker.start()
            return self._status_locked()

    def add_frame(self, raw_bgr: np.ndarray, view_bgr: np.ndarray, frame_meta: dict) -> None:
        with self._lock:
            if not self._recording or self._q is None:
                return
            q = self._q
            idx = self._frames
            self._frames += 1
        item = (idx, raw_bgr.copy(), view_bgr.copy(), dict(frame_meta, frame_idx=idx))
        try:
            q.put_nowait(item)
        except queue.Full:
            with self._lock:
                self._dropped += 1

    def add_event(self, event: dict) -> bool:
        with self._lock:
            if not self._recording or self._events_fh is None:
                return False
            rec = {"t": round(time.time(), 3), **event}
            self._events_fh.write(json.dumps(rec) + "\n")
            self._events_fh.flush()
            self._events += 1
            return True

    def stop(self) -> dict:
        with self._lock:
            if not self._recording:
                return self._status_locked()
            self._recording = False
            q = self._q
            worker = self._worker
            run_dir = self._run_dir
            fh = self._events_fh
            self._q = None
            self._worker = None
            self._events_fh = None
        if q is not None:
            try:
                q.put(None, timeout=2.0)
            except queue.Full:
                pass
        if worker is not None:
            worker.join(timeout=10.0)
        if fh is not None:
            try:
                fh.close()
            except OSError:
                pass
        if run_dir is not None:
            ended = time.time()
            meta = dict(
                self._meta,
                ended=time.strftime("%Y-%m-%d %H:%M:%S"),
                ended_ts=ended,
                duration_s=round(ended - self._started, 1),
                frames=self._frames,
                events=self._events,
                dropped_frames=self._dropped,
            )
            (run_dir / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
            self._message = f"Saved {self._frames} frames & {self._events} events to {run_dir.name}"
        with self._lock:
            return self._status_locked()

    def _run_writer(self, run_dir: Path, q: queue.Queue) -> None:
        raw_w = view_w = None
        frames_fh = open(run_dir / "frames.jsonl", "a", encoding="utf-8")
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        written = 0
        try:
            while True:
                item = q.get()
                if item is None:
                    break
                _, raw_bgr, view_bgr, fmeta = item
                if raw_w is None:
                    rh, rw = raw_bgr.shape[:2]
                    vh, vw = view_bgr.shape[:2]
                    raw_w = cv2.VideoWriter(str(run_dir / "raw.mp4"), fourcc, self._fps, (rw, rh))
                    view_w = cv2.VideoWriter(str(run_dir / "view.mp4"), fourcc, self._fps, (vw, vh))
                if raw_w.isOpened():
                    raw_w.write(raw_bgr)
                if view_w.isOpened():
                    view_w.write(view_bgr)
                if "detections" in fmeta:
                    fmeta = dict(fmeta, detections=[_compact_pred(p) for p in fmeta["detections"]])
                frames_fh.write(json.dumps(fmeta) + "\n")
                written += 1
                if written % 15 == 0:
                    frames_fh.flush()
                    if _free_gb(run_dir) < MIN_FREE_GB:
                        with self._lock:
                            self._recording = False
                            self._message = "Stopped sort recording: disk space low"
                        break
        finally:
            frames_fh.flush()
            frames_fh.close()
            if raw_w is not None:
                raw_w.release()
            if view_w is not None:
                view_w.release()

    def _status_locked(self) -> dict:
        base = self._run_dir or self._fixed_base or _pick_base_dir()
        return {
            "recording": self._recording,
            "folder": str(self._run_dir) if self._run_dir else self._last_folder,
            "frames": self._frames,
            "events": self._events,
            "dropped": self._dropped,
            "seconds": round(time.time() - self._started, 1) if self._recording else 0.0,
            "free_gb": round(_free_gb(base), 1),
            "message": self._message,
        }

    def status(self) -> dict:
        with self._lock:
            return self._status_locked()
