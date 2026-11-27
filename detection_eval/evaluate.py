"""Score a detector on a recording with ground truth (gt.json from ground_truth.py + labels).

Each frame is cropped to the belt (BELT_CROP, full-res pixels), optionally scaled down to
what the camera gives at a lower resolution, and passed to the detector. A prediction
matches a ground-truth object at box IoU >= MATCH_IOU (greedy, best IoU first).

- recall: whole objects (not cut by the image edge) that got any matching box
- class ok: of those, the share whose box has the right class
- false/frame: boxes that overlap no object at all (IoU < 0.1 with every object, cut ones included),
  per frame, over object frames and empty-belt frames together
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import cv2
import numpy as np

BELT_CROP = (662, 0, 1370, 1536)  # x1, y1, x2, y2 at 2048x1536: the belt, whole height
MATCH_IOU = 0.5
CLASSES = ("knife", "fork", "spoon")


def iou(a, b) -> float:
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def load(recording: Path) -> dict:
    gt = json.loads((recording / "gt.json").read_text())
    gt["frames"] = {int(k): v for k, v in gt["frames"].items()}
    return gt


def crop_frame(image: np.ndarray, scale: float) -> np.ndarray:
    """The belt strip, at `scale` of the recorded resolution (1/3.2 = the 640x480 camera mode)."""
    if scale != 1.0:
        image = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    x1, y1, x2, y2 = (int(round(v * scale)) for v in BELT_CROP)
    return image[y1:y2, x1:x2]


def to_full(box, scale: float):
    """A box in crop pixels back to full-res frame pixels."""
    return [box[0] / scale + BELT_CROP[0], box[1] / scale + BELT_CROP[1],
            box[2] / scale + BELT_CROP[0], box[3] / scale + BELT_CROP[1]]


def evaluate(recording: Path, predict, scale: float, frames=None, empty=None) -> dict:
    """predict(crop) -> [(box x1 y1 x2 y2 in crop pixels, class name, confidence)].

    `frames` / `empty`: the object and empty-belt frames to score (default all of gt.json's).
    """
    gt = load(recording)
    object_frames = sorted(gt["frames"]) if frames is None else sorted(frames)
    todo = object_frames + list(gt["empty"] if empty is None else empty)
    hits = {c: 0 for c in CLASSES}
    right = {c: 0 for c in CLASSES}
    total = {c: 0 for c in CLASSES}
    false, times, per_frame = 0, [], {}
    for index in todo:
        image = cv2.imread(str(recording / f"{index:06d}.jpg"))
        crop = crop_frame(image, scale)
        started = time.perf_counter()
        preds = predict(crop)
        times.append(time.perf_counter() - started)
        boxes = [(to_full(b, scale), name, conf) for b, name, conf in preds]
        objects = gt["frames"].get(index, [])
        pairs = sorted(((iou(b[0], o["box"]), pi, oi) for pi, b in enumerate(boxes) for oi, o in enumerate(objects)), reverse=True)
        used_p, used_o = set(), {}
        for value, pi, oi in pairs:
            if value >= MATCH_IOU and pi not in used_p and oi not in used_o:
                used_p.add(pi)
                used_o[oi] = pi
        for oi, o in enumerate(objects):
            if o["cut"] or o["class"] not in CLASSES:
                continue
            total[o["class"]] += 1
            if oi in used_o:
                hits[o["class"]] += 1
                right[o["class"]] += boxes[used_o[oi]][1] == o["class"]
        for pi, b in enumerate(boxes):
            if pi not in used_p and all(iou(b[0], o["box"]) < 0.1 for o in objects):
                false += 1
        per_frame[index] = boxes
    n = sum(total.values())
    return {
        "recall": {c: hits[c] / total[c] if total[c] else None for c in CLASSES} | {"all": sum(hits.values()) / n},
        "class_ok": {c: right[c] / hits[c] if hits[c] else None for c in CLASSES} | {"all": sum(right.values()) / max(1, sum(hits.values()))},
        "false_per_frame": false / len(todo),
        "ms": 1000 * float(np.median(times[5:] or times)),
        "objects": total,
        "boxes": per_frame,
    }


def summary(name: str, result: dict) -> str:
    r, c = result["recall"], result["class_ok"]
    fmt = lambda v: "  -  " if v is None else f"{100 * v:4.0f}%"
    return (f"{name:42s} recall knife {fmt(r['knife'])} fork {fmt(r['fork'])} spoon {fmt(r['spoon'])} all {fmt(r['all'])} | "
            f"class ok knife {fmt(c['knife'])} fork {fmt(c['fork'])} spoon {fmt(c['spoon'])} | "
            f"false/frame {result['false_per_frame']:.2f} | {result['ms']:.0f} ms")
