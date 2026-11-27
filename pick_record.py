"""Records a live run for review: what the tracker saw and which grip it chose, per frame and per track.

`live.py --record` makes a Recorder and calls `add` after every frame. Only frames with a detection are
kept, in grip_runs/live_<date>_<time>/ (not committed; grip_runs/latest points at the newest):

  NNNNNN.jpg      the detector's crop at 1/DOWN size, drawn: tracked outlines green, other detections
                  grey, open fingertips where the grip is (magenta thin, orange wide), id labels
  raw/NNNNNN.jpg  the same crop at full camera resolution, undrawn, so grip.choose can be rerun on it
  index.json      {"frames": [...], "tracks": {id: ...}}, rewritten every INDEX_EVERY_S

Each frame has `to_mm`: the 3x3 homography from its drawn image's pixels to belt mm, so a point clicked
on the image (pick_review.py) is turned into belt mm without the tracker. Per track and frame: `centre_mm`
(the point the grip is relative to, as on the live page) and `grip` (x_mm, y_mm of the grip centre in belt
mm, angle_deg, width_mm, thin), or None while no grip is known. JPEGs are written in a thread; when it
falls behind, raw crops are dropped first (counted in index.json as `raw_dropped`).
"""

from __future__ import annotations

import json
import queue
import threading
import time
from pathlib import Path

import cv2
import numpy as np

import belt_tracker
import gripper_spec

ROOT = Path(__file__).resolve().parent
RUNS = ROOT / "grip_runs"
DOWN = 3                # drawn image = crop / DOWN (a 2048x1536 crop of the belt -> about 250x500)
RAW_QUALITY = 90
DRAWN_QUALITY = 80
INDEX_EVERY_S = 2.0
QUEUE_MAX = 40          # frames waiting to be written before raw crops are dropped


def _img_px(view_pts, box, k: float) -> np.ndarray:
    """View pixels -> drawn image pixels (box = crop in source pixels, k = source px per view px)."""
    return (np.asarray(view_pts, np.float32).reshape(-1, 2) * k - [box[0], box[1]]) / DOWN


def image_to_mm(box, k: float) -> np.ndarray:
    """Homography from drawn image pixels to belt mm for a crop `box` (source px) at k source px per view px."""
    to_view = np.array([[DOWN / k, 0, box[0] / k], [0, DOWN / k, box[1] / k], [0, 0, 1]], np.float64)
    return belt_tracker.H.astype(np.float64) @ to_view


def track_grip(track: dict) -> tuple[list, dict | None]:
    """A track's reference point and its grip in belt mm, as the live page draws them (`_draw_grip`)."""
    at = track["points"][0] if track["points"] else track
    centre = [float(at["x_mm"]), float(at["y_mm"])]
    g = track.get("grip")
    if not g:
        return centre, None
    return centre, {"x_mm": centre[0] + g["dx_mm"], "y_mm": centre[1] + g["dy_mm"], "angle_deg": float(g["angle_deg"]),
                    "width_mm": float(g["width_mm"]), "thin": bool(g["thin"])}


def draw_frame(sub: np.ndarray, box, k: float, preds: list, tracks: list) -> np.ndarray:
    """The crop at 1/DOWN with outlines, grips and ids. `preds` in view px, `tracks` from belt_tracker.snapshot."""
    img = cv2.resize(sub, (sub.shape[1] // DOWN, sub.shape[0] // DOWN), interpolation=cv2.INTER_AREA)
    seen = [t for t in tracks if t["seen"]]
    seen_px = _img_px(belt_tracker.to_pixels(np.float32([[t["x_mm"], t["y_mm"]] for t in seen])), box, k) if seen else []
    for p in preds:
        c = _img_px([[p["x"], p["y"]]], box, k)[0]
        tracked = any(np.hypot(*(c - s)) * DOWN / k < 20 for s in seen_px)
        color = (80, 220, 80) if tracked else (160, 160, 160)
        if p.get("polygon") is not None:
            cv2.polylines(img, [np.int32(np.round(_img_px(p["polygon"], box, k)))], True, color, 1, cv2.LINE_AA)
        else:
            w, h = p["width"] * k / DOWN / 2, p["height"] * k / DOWN / 2
            cv2.rectangle(img, (int(c[0] - w), int(c[1] - h)), (int(c[0] + w), int(c[1] + h)), color, 1)
    for track, s in zip(seen, seen_px):
        _, g = track_grip(track)
        if g is not None:
            a = np.radians(g["angle_deg"])
            along, close = np.array([np.cos(a), np.sin(a)]), np.array([-np.sin(a), np.cos(a)])
            hw, ht = gripper_spec.TOOL_WIDTH_MM / 2, gripper_spec.FINGER_THICK_MM / 2
            for side in (-1, 1):
                mid = np.array([g["x_mm"], g["y_mm"]]) + side * (gripper_spec.OPEN_GAP_MM / 2 + ht) * close
                corners = [mid + sa * hw * along + sb * ht * close for sa, sb in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
                pts = _img_px(belt_tracker.to_pixels(np.float32(corners)), box, k)
                cv2.fillPoly(img, [np.int32(np.round(pts))], (255, 0, 255) if g["thin"] else (0, 165, 255))
            c = _img_px(belt_tracker.to_pixels(np.float32([[g["x_mm"], g["y_mm"]]])), box, k)[0]
            cv2.circle(img, (int(round(c[0])), int(round(c[1]))), 2, (0, 255, 255), -1)
        org = (int(s[0]) + 8, int(s[1]))
        cv2.putText(img, str(track["id"]), org, cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(img, str(track["id"]), org, cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
    return img


class Recorder:
    def __init__(self, folder: Path | None = None):
        self.dir = folder or RUNS / time.strftime("live_%Y-%m-%d_%H-%M-%S")
        (self.dir / "raw").mkdir(parents=True, exist_ok=True)
        if folder is None:   # grip_runs/latest -> this run (only for real runs, not tests)
            latest = RUNS / "latest"
            try:
                if latest.is_symlink() or not latest.exists():
                    latest.unlink(missing_ok=True)
                    latest.symlink_to(self.dir.name)
            except OSError:
                pass
        self.frames: list[dict] = []
        self.tracks: dict[int, dict] = {}
        self.n = 0
        self.raw_dropped = 0
        self.last_index = 0.0
        self.jobs: queue.Queue = queue.Queue()
        self.lock = threading.Lock()   # frames/tracks are written by add and read by the writer thread
        threading.Thread(target=self._write, daemon=True, name="record").start()
        print(f"recording to {self.dir}", flush=True)

    def add(self, source: np.ndarray, box, k: float, preds: list, info: dict, t: float) -> None:
        """One frame: `source` the detector's source frame, `box` its crop there, k source px per view px,
        `preds` the whole detections in view px, `info` from belt_tracker.annotate, t the capture time."""
        if not preds:
            return
        with self.lock:
            self._add(source, box, k, preds, info, t)

    def _add(self, source, box, k, preds, info, t) -> None:
        x1, y1, x2, y2 = box
        sub = source[y1:y2, x1:x2]
        self.n += 1
        name = f"{self.n:06d}.jpg"
        entry = {"frame": self.n, "t": round(t, 3), "image": name, "raw": f"raw/{name}", "box": list(map(int, box)),
                 "k": k, "to_mm": [round(v, 9) for v in image_to_mm(box, k).ravel()], "detections": len(preds), "tracks": []}
        for track in info["tracks"]:
            if not track["seen"]:
                continue
            centre, g = track_grip(track)
            plan = info["plan"].get(track["id"], {})
            entry["tracks"].append({"id": track["id"], "centre_mm": [round(v, 1) for v in centre],
                                    "grip": None if g is None else {k_: round(v, 1) if isinstance(v, float) else v for k_, v in g.items()}})
            rec = self.tracks.setdefault(track["id"], {"first_t": round(t, 3), "frames": []})
            rec["frames"].append(self.n)
            rec["last_t"] = round(t, 3)
            rec["grip_status"] = plan.get("grip_status", rec.get("grip_status"))
            if "conf" in plan:
                rec["conf"], rec["detections"] = round(plan["conf"], 2), plan.get("detections")
            if g is not None:
                rec["grip"] = entry["tracks"][-1]["grip"]
        self.frames.append(entry)
        drawn = draw_frame(sub, box, k, preds, info["tracks"])
        raw = None if self.jobs.qsize() > QUEUE_MAX else sub.copy()
        if raw is None:
            self.raw_dropped += 1
            entry["raw"] = None
        self.jobs.put((name, drawn, raw))
        if t - self.last_index >= INDEX_EVERY_S:
            self.last_index = t
            self.jobs.put(None)

    def _write(self) -> None:
        while True:
            job = self.jobs.get()
            try:
                if job is None:
                    self.write_index()
                else:
                    name, drawn, raw = job
                    cv2.imwrite(str(self.dir / name), drawn, [cv2.IMWRITE_JPEG_QUALITY, DRAWN_QUALITY])
                    if raw is not None:
                        cv2.imwrite(str(self.dir / "raw" / name), raw, [cv2.IMWRITE_JPEG_QUALITY, RAW_QUALITY])
            except Exception as exc:   # a full disk must not stop the tracker
                print(f"recording failed: {exc}", flush=True)
            finally:
                self.jobs.task_done()

    def write_index(self) -> None:
        with self.lock:
            text = json.dumps({"frames": self.frames, "tracks": {str(k): v for k, v in self.tracks.items()},
                               "down": DOWN, "open_gap_mm": gripper_spec.OPEN_GAP_MM, "raw_dropped": self.raw_dropped})
        tmp = self.dir / "index.json.tmp"
        tmp.write_text(text)
        tmp.replace(self.dir / "index.json")

    def flush(self) -> None:
        """Wait until everything queued so far is on disk, index included (tests, shutdown)."""
        self.jobs.put(None)
        self.jobs.join()
