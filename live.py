"""Live cutlery detector and belt predictor.

Default detector is YOLOE-26l prompted with fork, knife, spoon, and cutlery.
The camera is on top. Every moving object gets its own prediction (still objects get none),
which continues across the black panel below it for at least 3 seconds once the object
leaves the frame. /pick lists all of them, earliest first.

`--detector rfdetr` runs the local Roboflow RF-DETR weights in RFDETR_WEIGHTS instead. RF-DETR gives
boxes only, so SAM2.1-tiny (SAM_WEIGHTS) outlines each box; the outline gives the tracker the object's
centre and angle, which the robot turns W to. `--no-sam` skips it (boxes only, no angle).
`--model NAME` runs any model from the model folder (detector_models.py; `--model selected` = the one
chosen on the touchscreen) through load_model. live_watch.sh runs it that way with --exit-on-camera-loss.

A webcam is opened at CAMERA_SIZE (1920x1200) with manual focus and turned CAMERA_ROTATE (180)
degrees; the page, crop, calibration and tracker work on a VIEW_WIDTH (640) wide view of it, and only
the detector sees the full-resolution crop (undistorted with the same lens when one is set).

HTTP: the page at /, /stream (the page's image; /stream?view=clean is the camera with outlines only, for the
touchscreen's front page), /pick for the robot (with camera_cal_id, a fingerprint of the camera
calibration), and /point: POST {"px": [x, y]} gives that pixel's belt mm, GET returns the last one
(the page's "Measure point", read by robot_calibration.py). Training pictures (frame_record.py, the
touchscreen's admin mode): POST /record/start [{"crop": [x1, y1, x2, y2]}] and /record/stop, GET /record
for the state and the offered crop, GET /snapshot for one undistorted view frame (JPEG) to draw it on.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import belt_tracker
import calibration
import depth_grip
import frame_record
import robot_calibration
import sort_record
import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent
# Roboflow RF-DETR weights, downloaded as in AGENTS.md "Roboflow RF-DETR" (detect_record.py uses the same).
RFDETR_WEIGHTS = ROOT / "models" / "elongated-metal-object-trial-6-rfdetr-small-t1" / "weights.pth"
SEG_WEIGHTS = ROOT / "models" / "segmentation-m6ocb-1-rfdetr-seg-nano-t1" / "weights.pth"
SEG_RESOLUTION = 312   # the seg model's training input (inference_config.json)
SEG_CONFIDENCE = 0.24  # Roboflow's recommended confidence for it
ORBBEC = "orbbec"      # --source orbbec: the Gemini 336L's colour stream (pyorbbecsdk), not V4L2
ORBBEC_SIZE = (1280, 800, 30)   # colour mode: the reference's intrinsics are for 1280x800
YOLOE_WEIGHTS = ROOT / "models" / "yoloe-26l-seg.pt"
# SAM2.1 tiny (Ultralytics), prompted with the RF-DETR boxes. At SAM_IMGSZ 512 it takes ~103 ms per
# crop on the Jetson and its outline's long axis matched the 2026-10-25 ground truth to 0.1 deg median
# (420 of 421 objects); 1024 gave the same angles at 286 ms.
SAM_WEIGHTS = ROOT / "models" / "sam2.1_t.pt"
SAM_IMGSZ = 512
CUTLERY_PROMPTS = ["fork", "knife", "spoon", "cutlery"]
HOST = "127.0.0.1"
PORT = 8770
SETTINGS_FILE = ROOT / "settings.json"
PLACEHOLDER_CALIBRATION = {"pixel_pts": belt_tracker.PIXEL_PTS.tolist(), "belt_mm": belt_tracker.BELT_MM.tolist()}
CROP_COLOR = (255, 220, 0)
MIN_CROP_PX = 16
# A detection with this share of its area inside a bigger detection is a duplicate.
CONTAINED = 0.8
# A detection this close to the crop's upstream or downstream edge is cut off: its centre is
# not the object's centre, so it stays out of the tracker (it is still drawn).
EDGE_PX = 4
# Webcams are opened at CAMERA_SIZE (MJPEG). Everything except the detector works on a view of
# the frame scaled to VIEW_WIDTH wide: the page, the crop, the calibration and the tracker, so
# the pixel settings made at 640x480 stay valid. The detector gets the crop at full resolution
# (YOLOE found 94 % of knives and 82 % of forks there against 67 % and 59 % in the camera's
# 640x480 mode, recording of 2026-10-25), and its boxes and outlines are scaled back to the view.
CAMERA_SIZE = (1920, 1200)  # the global shutter camera's largest mode (2026-11-20; the old UHD camera ran 2048x1536)
VIEW_WIDTH = 640
# Webcam frames are turned 180 degrees right after reading (--rotate), so the belt runs down the
# image as the page's black panel and the tracker's preview assume; the global shutter camera is
# mounted with the belt running up. A turn, not a flip: a flip would mirror the belt.
CAMERA_ROTATE = 180
# Manual focus that the current camera calibration was made at; autofocus drifts and changes the scale.
CAMERA_FOCUS = 20

_lock = threading.Lock()
_frame_cond = threading.Condition(_lock)
_frame_seq = 0
_jpeg: bytes | None = None
_jpeg_clean: bytes | None = None   # /stream?view=clean (clean_view), None while a placeholder shows
_full_viewers: int = 0
_clean_viewers: int = 0
_last_full_req: float = 0.0
_last_clean_req: float = 0.0
_stream_width: int = 0             # optional downscale width for /stream?view=clean (0 = keep VIEW_WIDTH 640)
STREAM_JPEG_QUALITY = 70           # lighter MJPEG encode/decode for touchscreen & browser streams
_robot_pose: dict | None = None    # coordinate check overlay from robot_panel.py (POST /robot_pose)
_robot_cal_cache: tuple[float | None, robot_calibration.RobotCal | None] = (None, None)
_status = {
    "ready": False,
    "message": "Starting",
    "detections": 0,
    "infer_ms": 0.0,
    "fps": 0.0,
    "confidence": 0.40,
    "source": "",
    "model_id": "",
    "title": "Live",
    "note": "",
    "belt_speed_mm_s": None,
    "tracks": 0,
    "objects_total": 0,   # moving objects found since start (belt_tracker.promoted_total)
    # Detection crop in camera pixels, [x1, y1, x2, y2], or None for the full frame.
    "crop": None,
    # Training pictures' rectangle (view pixels), set on the touchscreen; None = the detection crop.
    "record_crop": None,
    "frame": None,
    "canvas": None,
    "manual_speed": None,
    "speed_source": None,
    "grid": False,
    # Four clicked pixel points and their belt millimetres, or None for the placeholder.
    "calibration": None,
    "pick_line_mm": None,
    # From the most downstream point the camera sees to the pick line, along the belt.
    "pick_distance_mm": belt_tracker.PICK_DISTANCE_MM,
    # The camera pixel the pick distance is measured from, or None for the edge of the view.
    "pick_zero_px": None,
    # Last point clicked with "Measure point": {"px", "x_mm", "y_mm", "time"}, or None.
    "point": None,
    "picks": [],
    "previews": [],
    # Lens distortion from checkerboard views, or None. Frames are undistorted when set.
    "lens": None,
    "lens_views": 0,
}
# Calibration state the video loop shares with the page's buttons.
_raw_frame: np.ndarray | None = None  # latest camera frame, before undistortion
_clean_frame: np.ndarray | None = None  # latest frame detection ran on, undistorted
_views: list[np.ndarray] = []  # checkerboard corners for the lens, one entry per view
_flash: tuple[np.ndarray, float] | None = None  # corners to show briefly, and until when
_frames = frame_record.FrameRecorder()
_sort_rec = sort_record.SortRecorder()  # training pictures: every camera frame is offered to it


def load_env() -> None:
    path = ROOT / ".env"
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


def prediction_fields(pred) -> tuple[float, float, float, float, float, str]:
    if isinstance(pred, dict):
        name = pred.get("class") or pred.get("class_name") or "elongated metal object"
        return float(pred["x"]), float(pred["y"]), float(pred["width"]), float(pred["height"]), float(pred["confidence"]), str(name)
    name = getattr(pred, "class_name", None) or getattr(pred, "class", None) or "elongated metal object"
    return float(pred.x), float(pred.y), float(pred.width), float(pred.height), float(pred.confidence), str(name)


SAVED = ("crop", "record_crop", "manual_speed", "grid", "calibration", "lens", "pick_distance_mm", "pick_zero_px")


def load_settings() -> None:
    if not SETTINGS_FILE.exists():
        return
    try:
        apply_settings(json.loads(SETTINGS_FILE.read_text(encoding="utf-8")), save=False)
    except (ValueError, TypeError, KeyError) as exc:
        print(f"ignoring {SETTINGS_FILE.name}: {exc}", flush=True)


def apply_settings(data: dict, save: bool = True) -> None:
    """Validate and apply settings from the page or the settings file. Raises ValueError."""
    changes = {}
    if "confidence" in data:
        changes["confidence"] = min(0.95, max(0.05, float(data["confidence"])))
    for key in ("crop", "record_crop"):
        if key in data:
            crop = data[key]
            if crop is not None:
                crop = [int(v) for v in crop]
                if len(crop) != 4:
                    raise ValueError("crop needs four numbers")
                crop = [min(crop[0], crop[2]), min(crop[1], crop[3]), max(crop[0], crop[2]), max(crop[1], crop[3])]
            changes[key] = crop
    if "manual_speed" in data:
        speed = data["manual_speed"]
        speed = None if speed in (None, "") else float(speed)
        if speed is not None and not 0 < speed < 10000:
            raise ValueError("belt speed must be between 0 and 10000 mm/s")
        changes["manual_speed"] = speed
    if "grid" in data:
        changes["grid"] = bool(data["grid"])
    if "pick_distance_mm" in data:
        distance = float(data["pick_distance_mm"])
        if not 0 <= distance < 10000:
            raise ValueError("pick distance must be between 0 and 10000 mm")
        changes["pick_distance_mm"] = distance
    if "pick_zero_px" in data:
        zero = data["pick_zero_px"]
        if zero is not None:
            zero = [float(v) for v in zero]
            if len(zero) != 2:
                raise ValueError("zero point needs x and y")
        changes["pick_zero_px"] = zero
    if "calibration" in data:
        cal = data["calibration"]
        if cal is not None and "belt_mm" not in cal:
            # From the page: a sheet of known size with corners clicked in order.
            length, width = float(cal["length_mm"]), float(cal["width_mm"])
            offset = float(cal.get("edge_offset_mm", 0))
            if length <= 0 or width <= 0:
                raise ValueError("sheet length and width must be positive")
            cal = {
                "pixel_pts": [[float(x), float(y)] for x, y in cal["pixel_pts"]],
                "belt_mm": [[0, offset], [length, offset], [length, offset + width], [0, offset + width]],
            }
        chosen = cal or PLACEHOLDER_CALIBRATION
        belt_tracker.set_calibration(chosen["pixel_pts"], chosen["belt_mm"])
        changes["calibration"] = cal
    if "lens" in data:
        lens = data["lens"]
        if lens is not None:
            calibration.Undistorter(lens)  # rejects a malformed lens before it is saved
        changes["lens"] = lens
    if "manual_speed" in changes:
        belt_tracker.manual_speed = changes["manual_speed"]
    if "pick_distance_mm" in changes:
        belt_tracker.set_pick_distance(changes["pick_distance_mm"])
    if "pick_zero_px" in changes:
        belt_tracker.set_pick_zero(changes["pick_zero_px"])
    with _lock:
        _status.update(changes)
        saved = {key: _status[key] for key in SAVED}
    if save:
        SETTINGS_FILE.write_text(json.dumps(saved, indent=2), encoding="utf-8")


def camera_cal_id() -> str:
    """Short fingerprint of the belt calibration and lens. robot_calibration.py saves it, so the
    robot scripts can tell when the camera was recalibrated after the robot was."""
    with _lock:
        key = json.dumps({"calibration": _status["calibration"], "lens": _status["lens"]}, sort_keys=True)
    return hashlib.sha1(key.encode()).hexdigest()[:10]


def measure_point(px) -> dict:
    """Belt mm of a clicked camera pixel (undistorted pixels, the ones the page shows). Kept as
    the last measured point for GET /point. Raises ValueError."""
    px = [float(v) for v in px]
    if len(px) != 2:
        raise ValueError("point needs x and y")
    x_mm, y_mm = (float(v) for v in belt_tracker.to_belt_mm([px])[0])
    point = {"px": [round(px[0], 1), round(px[1], 1)], "x_mm": round(x_mm, 1), "y_mm": round(y_mm, 1), "time": time.time()}
    with _lock:
        _status["point"] = point
    return point


def record_crops() -> dict:
    """GET /record's crop fields, view pixels: `record_crop` = what Record offers (the saved training
    rectangle, else the detection crop, else the whole view), `detection_crop`, and `view` [w, h]."""
    with _lock:
        frame, saved, detection = _clean_frame, _status["record_crop"], _status["crop"]
    if frame is None:
        return {"record_crop": saved or detection, "detection_crop": detection, "view": None}
    h, w = frame.shape[:2]
    detection = clamp_crop(detection, w, h)
    offered = clamp_crop(saved, w, h) or detection or (0, 0, w, h)
    return {"record_crop": list(offered), "detection_crop": list(detection) if detection else None, "view": [w, h]}


def record_payload(status: dict | None = None) -> dict:
    """Status dict for GET /record, POST /record/start and POST /record/stop, including pending upload MB."""
    st = status if status is not None else _frames.status()
    out = dict(st, **record_crops())
    try:
        import roboflow_upload
        active = st["folder"] if st.get("recording") else None
        out["pending"] = roboflow_upload.pending_summary(skip=active)
    except Exception:
        out["pending"] = {"files": 0, "folders": 0, "bytes": 0, "mb": 0.0}
    return out


def start_recording(data: dict) -> dict:
    """POST /record/start: `{"crop": [x1, y1, x2, y2]}` (view pixels) saves that as the training rectangle,
    `{"crop": null}` goes back to the detection crop, no "crop" keeps the saved one. Returns the status."""
    if "crop" in data:
        apply_settings({"record_crop": data["crop"]})
    crop = record_crops()["record_crop"]
    return record_payload(_frames.start(crop))


def clamp_crop(crop, width: int, height: int) -> tuple[int, int, int, int] | None:
    """The crop inside the frame, or None when unset or too small to use."""
    if not crop:
        return None
    x1, x2 = sorted((int(crop[0]), int(crop[2])))
    y1, y2 = sorted((int(crop[1]), int(crop[3])))
    x1, x2 = max(0, x1), min(width, x2)
    y1, y2 = max(0, y1), min(height, y2)
    if x2 - x1 < MIN_CROP_PX or y2 - y1 < MIN_CROP_PX:
        return None
    return x1, y1, x2, y2


def shift(pred, dx: int, dy: int, scale: float = 1.0) -> dict:
    """A detection from the crop, moved back into the frame by (dx, dy) and then divided by
    `scale`: from full-resolution crop pixels to view pixels when scale = camera width / view width."""
    cx, cy, w, h, score, name = prediction_fields(pred)
    polygon = pred.get("polygon") if isinstance(pred, dict) else None
    return {
        "x": (cx + dx) / scale, "y": (cy + dy) / scale, "width": w / scale, "height": h / scale,
        "confidence": score, "class": name,
        "polygon": None if polygon is None else (polygon + np.float32([dx, dy])) / np.float32(scale),
    }


def drop_contained(preds: list[dict]) -> list[dict]:
    """Remove detections that lie inside another detection. The outer box is kept.

    Two boxes of the same size keep the more confident one.
    """
    boxes = [(p["x"] - p["width"] / 2, p["y"] - p["height"] / 2, p["x"] + p["width"] / 2, p["y"] + p["height"] / 2) for p in preds]
    areas = [max(0.0, x2 - x1) * max(0.0, y2 - y1) for x1, y1, x2, y2 in boxes]
    rank = [(area, p["confidence"], -i) for i, (area, p) in enumerate(zip(areas, preds))]
    kept = []
    for i, (a, pred) in enumerate(zip(boxes, preds)):
        duplicate = False
        for j, b in enumerate(boxes):
            if j == i or rank[j] <= rank[i]:
                continue
            overlap = max(0.0, min(a[2], b[2]) - max(a[0], b[0])) * max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
            if overlap >= CONTAINED * areas[i]:
                duplicate = True
                break
        if not duplicate:
            kept.append(pred)
    return kept


def drop_edge_cut(preds: list[dict], crop: tuple[int, int, int, int], direction) -> list[dict]:
    """Remove detections touching the crop edges the belt carries objects in and out over."""
    x1, y1, x2, y2 = crop
    along_y = abs(direction[1]) >= abs(direction[0])
    kept = []
    for p in preds:
        if along_y:
            lo, hi, a, b = p["y"] - p["height"] / 2, p["y"] + p["height"] / 2, y1, y2
        else:
            lo, hi, a, b = p["x"] - p["width"] / 2, p["x"] + p["width"] / 2, x1, x2
        if lo > a + EDGE_PX and hi < b - EDGE_PX:
            kept.append(p)
    return kept


def shade_outside(image: np.ndarray, crop: tuple[int, int, int, int] | None) -> None:
    """Dim the camera outside the crop and outline the part detection runs on."""
    if crop is None:
        return
    x1, y1, x2, y2 = crop
    inside = image[y1:y2, x1:x2].copy()
    image[:] = (image * 0.3).astype(np.uint8)
    image[y1:y2, x1:x2] = inside
    cv2.rectangle(image, (x1, y1), (x2 - 1, y2 - 1), CROP_COLOR, 2)
    label = f"detection crop {x2 - x1}x{y2 - y1}"
    top = y1 + 20 if y1 < 24 else y1 - 8
    cv2.putText(image, label, (x1 + 4, top), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 3, cv2.LINE_AA)
    cv2.putText(image, label, (x1 + 4, top), cv2.FONT_HERSHEY_SIMPLEX, 0.5, CROP_COLOR, 1, cv2.LINE_AA)


def draw(frame: np.ndarray, preds: list, infer_ms: float, crop: tuple[int, int, int, int] | None = None) -> np.ndarray:
    image = frame.copy()
    shade_outside(image, crop)
    for pred in preds:
        cx, cy, w, h, score, name = prediction_fields(pred)
        x1 = int(round(cx - w / 2))
        y1 = int(round(cy - h / 2))
        x2 = int(round(cx + w / 2))
        y2 = int(round(cy + h / 2))
        cv2.rectangle(image, (x1, y1), (x2, y2), (80, 220, 80), 1)
        if pred.get("polygon") is not None:
            cv2.polylines(image, [np.int32(np.round(pred["polygon"]))], True, (80, 220, 80), 2, cv2.LINE_AA)
        label = f"{name} {score:.2f}"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)
        top = max(0, y1 - th - 8)
        cv2.rectangle(image, (x1, top), (x1 + tw + 8, top + th + 8), (80, 220, 80), -1)
        cv2.putText(image, label, (x1 + 4, top + th + 2), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 1, cv2.LINE_AA)
    banner = f"{len(preds)}  {infer_ms:.0f} ms"
    cv2.putText(image, banner, (16, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 0), 4, cv2.LINE_AA)
    cv2.putText(image, banner, (16, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (240, 240, 240), 1, cv2.LINE_AA)
    return image


def extend_for_prediction(camera: np.ndarray) -> np.ndarray:
    """Camera first, then a black continuation in the same pixel space.

    The black panel goes below the camera when the belt runs down the image,
    and to the right when it runs across.
    """
    height, width = camera.shape[:2]
    dx, dy = belt_tracker.travel_direction()
    line = belt_tracker.pick_line_pixels()
    if abs(dy) > abs(dx):
        # Tall enough to show the pick line, within reason.
        extra = int(min(4 * height, max(height, line[:, 1].max() - height + 80)))
        canvas = np.zeros((height + extra, width, 3), dtype=np.uint8)
        canvas[:height] = camera
        cv2.line(canvas, (0, height), (width - 1, height), (70, 70, 70), 1)
        cv2.putText(canvas, "out of sight", (24, height + 42), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (150, 150, 150), 1, cv2.LINE_AA)
        return canvas
    extra = int(min(4 * width, max(width, line[:, 0].max() - width + 80)))
    canvas = np.zeros((height, width + extra, 3), dtype=np.uint8)
    canvas[:, :width] = camera
    cv2.line(canvas, (width, 0), (width, height - 1), (70, 70, 70), 1)
    cv2.putText(canvas, "out of sight", (width + 24, 42), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (150, 150, 150), 1, cv2.LINE_AA)
    return canvas


def encode(image: np.ndarray, quality: int = 80) -> bytes:
    ok, buf = cv2.imencode(".jpg", image, [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)])
    if not ok:
        raise RuntimeError("Could not encode frame")
    return buf.tobytes()


def _downscale_stream(image: np.ndarray, width: int) -> np.ndarray:
    if width <= 0 or image.shape[1] <= width:
        return image
    h = max(2, int(round(image.shape[0] * width / image.shape[1])))
    return cv2.resize(image, (width, h), interpolation=cv2.INTER_AREA)


def publish(image: np.ndarray, clean: np.ndarray | None = None, **status) -> None:
    """New page image (and the clean view for /stream?view=clean; None = the same image, e.g. a placeholder).
    Skips JPEG encoding for streams with no active viewer once a first frame is cached."""
    global _jpeg, _jpeg_clean, _frame_seq
    now_req = time.monotonic()
    with _frame_cond:
        need_full = _full_viewers > 0 or (now_req - _last_full_req) < 5.0 or _jpeg is None or clean is None
        need_clean = clean is not None and (_clean_viewers > 0 or (now_req - _last_clean_req) < 5.0 or _jpeg_clean is None)
        sw = _stream_width
    payload = encode(image, STREAM_JPEG_QUALITY if clean is not None else 80) if need_full else None
    clean_payload = encode(_downscale_stream(clean, sw), STREAM_JPEG_QUALITY) if need_clean else None
    with _frame_cond:
        if payload is not None:
            _jpeg = payload
        if clean is None:
            _jpeg_clean = None
        elif clean_payload is not None:
            _jpeg_clean = clean_payload
        _frame_seq += 1
        _status.update(status)
        _frame_cond.notify_all()


CLEAN_LINE = (255, 255, 255)   # clean view: outline colour (BGR) and width; white reads best on the blue belt
CLEAN_WIDTH = 2


def clean_view(frame: np.ndarray, preds: list, crop: tuple[int, int, int, int] | None) -> np.ndarray:
    """The touchscreen front page's camera image: the frame with a thin outline (or box) around each
    detection and the area outside the crop slightly darker; no text, fill, grid or prediction panel."""
    image = frame.copy()
    if crop is not None:
        x1, y1, x2, y2 = crop
        mask = np.ones(image.shape[:2], bool)
        mask[y1:y2, x1:x2] = False
        image[mask] = (image[mask] * 0.55).astype(np.uint8)
    for pred in preds:
        if pred.get("polygon") is not None:
            cv2.polylines(image, [np.int32(np.round(pred["polygon"]))], True, CLEAN_LINE, CLEAN_WIDTH, cv2.LINE_AA)
        else:
            cx, cy, w, h, _, _ = prediction_fields(pred)
            cv2.rectangle(image, (int(cx - w / 2), int(cy - h / 2)), (int(cx + w / 2), int(cy + h / 2)), CLEAN_LINE, CLEAN_WIDTH, cv2.LINE_AA)
    return image


def placeholder(text: str) -> np.ndarray:
    image = np.zeros((720, 1280, 3), dtype=np.uint8)
    image[:] = (18, 18, 18)
    cv2.putText(image, text, (40, 360), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (230, 230, 230), 2, cv2.LINE_AA)
    return image


def lock_focus(cap: cv2.VideoCapture, focus: int) -> None:
    """Turn autofocus off for real and set manual focus. The UHD CAMERA reports autofocus 0 but keeps
    hunting (focus 14..30 within 20 s) unless autofocus is switched on and then off while it streams."""
    for _ in range(5):
        cap.read()
    cap.set(cv2.CAP_PROP_AUTOFOCUS, 1)
    time.sleep(0.3)
    cap.read()
    cap.set(cv2.CAP_PROP_AUTOFOCUS, 0)
    time.sleep(0.3)
    cap.read()
    cap.set(cv2.CAP_PROP_FOCUS, focus)


class OrbbecCapture:
    """The Orbbec's colour (and optional aligned depth) stream behind cv2.VideoCapture's interface."""

    def __init__(self, with_depth: bool = True):
        import pyorbbecsdk as ob
        self.pipe = ob.Pipeline()
        self.align = None
        self.frame = None
        self.depth_frame = None
        self.last_depth_mm: np.ndarray | None = None
        w, h, fps = ORBBEC_SIZE
        depth_ok = False
        if with_depth and depth_grip.latest_reference() is not None:
            for (dfps, dw, dh) in ((30, 640, 400), (30, w, h), (15, 640, 400), (15, w, h)):
                try:
                    cfg = ob.Config()
                    cp = self.pipe.get_stream_profile_list(ob.OBSensorType.COLOR_SENSOR).get_video_stream_profile(w, h, ob.OBFormat.RGB, dfps)
                    dp = self.pipe.get_stream_profile_list(ob.OBSensorType.DEPTH_SENSOR).get_video_stream_profile(dw, dh, ob.OBFormat.Y16, dfps)
                    cfg.enable_stream(cp)
                    cfg.enable_stream(dp)
                    cfg.set_frame_aggregate_output_mode(ob.OBFrameAggregateOutputMode.FULL_FRAME_REQUIRE)
                    self.pipe.enable_frame_sync()
                    self.pipe.start(cfg)
                    self.align = ob.AlignFilter(align_to_stream=ob.OBStreamType.COLOR_STREAM)
                    depth_ok = True
                    print(f"orbbec: colour ({w}x{h}) + aligned depth ({dw}x{dh}) @ {dfps} fps", flush=True)
                    break
                except Exception as exc:
                    print(f"orbbec: depth profile {dw}x{dh}@{dfps} failed ({exc})", flush=True)
                    try:
                        self.pipe.stop()
                    except Exception:
                        pass
                    self.pipe = ob.Pipeline()
            if not depth_ok:
                print("orbbec: all depth profiles failed, falling back to colour only", flush=True)
        if not depth_ok:
            cfg = ob.Config()
            cfg.enable_stream(self.pipe.get_stream_profile_list(ob.OBSensorType.COLOR_SENSOR).get_video_stream_profile(w, h, ob.OBFormat.RGB, fps))
            self.pipe.start(cfg)

    def isOpened(self) -> bool:
        return True

    def grab(self) -> bool:
        for _ in range(5):   # wait_for_frames returns None on a 1 s timeout
            fs = self.pipe.wait_for_frames(1000)
            if not fs:
                continue
            if fs.get_color_frame():
                self._raw_fs = fs
                return True
        return False

    def retrieve(self):
        fs = getattr(self, "_raw_fs", None)
        if fs is None:
            return False, None
        # Run CPU AlignFilter ONLY on frames actually consumed by inference (not 15x/sec in grabber!)
        if self.align is not None:
            aligned = self.align.process(fs)
            if not aligned:
                return False, None
            fs = aligned.as_frame_set()
        c = fs.get_color_frame()
        if not c:
            return False, None
        rgb = np.asanyarray(c.get_data()).reshape(c.get_height(), c.get_width(), 3)
        d = fs.get_depth_frame() if self.align is not None else None
        if d is not None:
            self.last_depth_mm = (
                np.frombuffer(d.get_data(), np.uint16).reshape(d.get_height(), d.get_width()).astype(np.float32)
                * d.get_depth_scale()
            )
        else:
            self.last_depth_mm = None
        return True, cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)

    def read(self):
        return self.retrieve() if self.grab() else (False, None)

    def set(self, *args) -> bool:
        return False

    def get(self, *args) -> float:
        return 0.0


def is_camera(source: str) -> bool:
    return source.isdigit() or source == ORBBEC


def open_capture(source: str, size: tuple[int, int] | None = CAMERA_SIZE) -> cv2.VideoCapture:
    """Open a video source. A webcam is set to MJPEG at `size` (None = its default) and manual focus CAMERA_FOCUS;
    ORBBEC opens the Gemini 336L's colour stream (OrbbecCapture)."""
    if source == ORBBEC:
        return OrbbecCapture()
    if source.isdigit():
        cap = cv2.VideoCapture(int(source))
        if size is not None:
            cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, size[0])
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, size[1])
            cap.set(cv2.CAP_PROP_FPS, 30)
        lock_focus(cap, CAMERA_FOCUS)
        print(f"camera {cap.get(cv2.CAP_PROP_FRAME_WIDTH):.0f}x{cap.get(cv2.CAP_PROP_FRAME_HEIGHT):.0f}, "
              f"autofocus {cap.get(cv2.CAP_PROP_AUTOFOCUS):.0f}, focus {cap.get(cv2.CAP_PROP_FOCUS):.0f}", flush=True)
    else:
        cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video source {source}")
    return cap


def view_of(full: np.ndarray) -> tuple[np.ndarray, float]:
    """The frame scaled to VIEW_WIDTH wide, and the scale (full width / view width). Unchanged when already that wide."""
    width = full.shape[1]
    if width == VIEW_WIDTH:
        return full, 1.0
    scale = width / VIEW_WIDTH
    size = (VIEW_WIDTH, int(round(full.shape[0] / scale)))
    return cv2.resize(full, size, interpolation=cv2.INTER_AREA), scale


class LatestFrame:
    """Reads a camera in its own thread and keeps only the newest frame and its time.

    Without this, frames queue up in the driver whenever detection is slower than
    the camera, and each one is processed late while stamped with the current time.
    """

    def __init__(self, cap: cv2.VideoCapture):
        self.cap = cap
        self.cap_lock = threading.Lock()
        self.cond = threading.Condition()
        self.ok, self.frame, self.depth, self.stamp, self.seq = True, None, None, 0.0, 0
        threading.Thread(target=self._run, daemon=True).start()

    def _run(self) -> None:
        is_orbbec = isinstance(self.cap, OrbbecCapture)
        while True:
            # Drain camera at native FPS without blocking read() during wait_for_frames()!
            if is_orbbec:
                ok = self.cap.grab()
            else:
                with self.cap_lock:
                    ok = self.cap.grab()
            stamp = time.time()
            with self.cond:
                self.ok, self.stamp = ok, stamp
                self.seq += 1
                self.cond.notify_all()
            if not ok:
                return

    def read(self, last_seq: int) -> tuple[bool, np.ndarray | None, float, int]:
        """The newest frame after `last_seq`, decoding/aligning ONLY the frame we actually consume."""
        with self.cond:
            fresh = self.cond.wait_for(lambda: self.seq != last_seq, timeout=2.0)
            if not (self.ok and fresh):
                return False, None, self.stamp, self.seq
            stamp, seq = self.stamp, self.seq
        if isinstance(self.cap, OrbbecCapture):
            ok, frame = self.cap.retrieve()
            depth = getattr(self.cap, "last_depth_mm", None) if ok else None
        else:
            with self.cap_lock:
                ok, frame = self.cap.retrieve()
                depth = getattr(self.cap, "last_depth_mm", None) if ok else None
        self.frame, self.depth = frame, depth
        return ok, frame, stamp, seq


def mask_outline(mask: np.ndarray) -> np.ndarray | None:
    """The largest outer contour of a binary mask as an (N, 2) float32 polygon in the mask's pixels,
    or None when it has no contour of 3 or more points."""
    contours, _ = cv2.findContours((np.asarray(mask) > 0.5).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    best = max(contours, key=cv2.contourArea)
    return best.reshape(-1, 2).astype(np.float32) if len(best) >= 3 else None


def load_sam(weights: Path = SAM_WEIGHTS):
    """SAM2 prompted with boxes; outline(BGR crop, detections) sets each detection's "polygon" (crop pixels)."""
    from ultralytics import SAM

    if not weights.exists():
        from ultralytics.utils.downloads import attempt_download_asset

        weights.parent.mkdir(parents=True, exist_ok=True)
        Path(attempt_download_asset(weights.name)).replace(weights)
    model = SAM(str(weights))
    device = torch_device()

    def outline(frame: np.ndarray, preds: list[dict]) -> list[dict]:
        if not preds:
            return preds
        boxes = [[p["x"] - p["width"] / 2, p["y"] - p["height"] / 2, p["x"] + p["width"] / 2, p["y"] + p["height"] / 2]
                 for p in preds]
        result = model(frame, bboxes=boxes, imgsz=SAM_IMGSZ, device=device, verbose=False)[0]
        masks = result.masks.data.cpu().numpy() if result.masks is not None else []
        for pred, mask in zip(preds, masks):
            pred["polygon"] = mask_outline(mask)
        return preds

    return outline


def unrotate_points(pts: np.ndarray, rotate: int, width: int, height: int) -> np.ndarray:
    """Points (N x 2, x y) in a crop turned `rotate` degrees clockwise (0/90/180/270) back to the
    unturned crop, which is `width` x `height`."""
    x, y = pts[:, 0], pts[:, 1]
    if rotate == 90:     # turned (x, y) = (height - 1 - y, x)
        x, y = y, height - 1 - x
    elif rotate == 180:
        x, y = width - 1 - x, height - 1 - y
    elif rotate == 270:  # turned (x, y) = (y, width - 1 - x)
        x, y = width - 1 - y, x
    return np.stack([x, y], -1).astype(np.float32)


TURNS = {90: cv2.ROTATE_90_CLOCKWISE, 180: cv2.ROTATE_180, 270: cv2.ROTATE_90_COUNTERCLOCKWISE}


def letterbox_image(rgb: np.ndarray, pad_value: int = 114) -> tuple[np.ndarray, tuple[int, int, int, int]]:
    """Pad an (H, W, 3) RGB image symmetrically to square; returns (padded, (pad_x, pad_y, w, h))."""
    h, w = rgb.shape[:2]
    side = max(w, h)
    px, py = (side - w) // 2, (side - h) // 2
    if w == h:
        return rgb, (0, 0, w, h)
    out = np.full((side, side, 3), pad_value, dtype=np.uint8)
    out[py:py + h, px:px + w] = rgb
    return out, (px, py, w, h)


def tile2x1_boxes(w: int, h: int, overlap: float = 0.12) -> list[tuple[int, int, int, int]]:
    """Two overlapping horizontal tiles (x0, y0, x1, y1) for wide crops; single box if not wide."""
    if w <= int(round(h * 1.2)):
        return [(0, 0, w, h)]
    tw = min(w, max(1, int(math.ceil(w * (1.0 + overlap) / 2.0))))
    return [(0, 0, tw, h), (w - tw, 0, w, h)]


def merge_tile_masks(
    tile_preds: list[tuple[tuple[int, int, int, int], list[dict]]],
    h: int,
    w: int,
    overlap_merge: float = 0.25,
    contain_suppress: float = 0.75,
) -> list[dict]:
    """Project tile masks back to (h, w), merge cross-tile masks on the same piece, suppress duplicates."""
    items = []
    for t_idx, ((x0, y0, x1, y1), preds) in enumerate(tile_preds):
        th, tw = y1 - y0, x1 - x0
        for p in preds:
            m_tile = np.asarray(p["mask"], dtype=bool)
            if m_tile.shape != (th, tw) or not m_tile.any():
                continue
            full = np.zeros((h, w), dtype=bool)
            full[y0:y1, x0:x1] = m_tile
            items.append({"mask": full, "score": float(p["score"]), "class_id": int(p.get("class_id", 0)), "tiles": {t_idx}})
    if len(items) <= 1:
        return [{"mask": it["mask"], "score": it["score"], "class_id": it["class_id"]} for it in items]

    boxes = [b for b, _ in tile_preds]
    ox0, ox1 = (boxes[1][0], boxes[0][2]) if len(boxes) == 2 else (0, 0)
    items.sort(key=lambda it: -it["score"])

    merged = True
    while merged:
        merged = False
        for i in range(len(items)):
            for j in range(i + 1, len(items)):
                a, b = items[i], items[j]
                if a["class_id"] != b["class_id"] or not a["tiles"].isdisjoint(b["tiles"]):
                    continue
                inter = int(np.logical_and(a["mask"], b["mask"]).sum())
                if inter == 0:
                    if ox0 == ox1 and 0 < ox0 < w:
                        touch = (a["mask"][:, ox0 - 1] & b["mask"][:, ox0]).any() or (b["mask"][:, ox0 - 1] & a["mask"][:, ox0]).any()
                        if not touch:
                            continue
                    else:
                        continue
                else:
                    area_min = max(1, min(int(a["mask"].sum()), int(b["mask"].sum())))
                    ratio = inter / area_min
                    band_iou = 0.0
                    if ox1 > ox0:
                        ba, bb = a["mask"][:, ox0:ox1], b["mask"][:, ox0:ox1]
                        bu = int(np.logical_or(ba, bb).sum())
                        if bu > 0:
                            band_iou = int(np.logical_and(ba, bb).sum()) / bu
                    if ratio < overlap_merge and band_iou < overlap_merge:
                        continue
                a["mask"] = np.logical_or(a["mask"], b["mask"])
                a["score"] = max(a["score"], b["score"])
                a["tiles"] |= b["tiles"]
                del items[j]
                merged = True
                break
            if merged:
                break

    items.sort(key=lambda it: -it["score"])
    kept = []
    for it in items:
        area = int(it["mask"].sum())
        if area == 0:
            continue
        if any(k["class_id"] == it["class_id"] and int(np.logical_and(it["mask"], k["mask"]).sum()) / area >= contain_suppress for k in kept):
            continue
        kept.append(it)
    return [{"mask": it["mask"], "score": it["score"], "class_id": it["class_id"]} for it in kept]


def run_rfdetr_preprocessed(net, rgb: np.ndarray, confidence: float, seg: bool, preprocess: dict | None) -> list[dict]:
    """Run RF-DETR with the shared robot.json preprocess contract (stretch | letterbox | tile2x1).
    Returns [{"xyxy": (x1,y1,x2,y2), "score": float, "class_id": int, "mask": bool array | None}] in rgb pixels."""
    cfg = preprocess or {"mode": "stretch"}
    mode = cfg.get("mode", "stretch")
    h, w = rgb.shape[:2]

    def unpack(det):
        ids = det.class_id if det.class_id is not None else [0] * len(det)
        masks = det.mask if seg and det.mask is not None else [None] * len(det)
        return [{"xyxy": tuple(box), "score": float(conf), "class_id": int(c), "mask": m}
                for box, conf, c, m in zip(det.xyxy.astype(float).tolist(), det.confidence, ids, masks)]

    if mode == "letterbox":
        padded, (px, py, rw, rh) = letterbox_image(rgb, int(cfg.get("pad_value", 114)))
        out = []
        for p in unpack(net.predict(padded, threshold=confidence)):
            x1, y1, x2, y2 = p["xyxy"]
            x1, x2 = max(0.0, min(float(rw), x1 - px)), max(0.0, min(float(rw), x2 - px))
            y1, y2 = max(0.0, min(float(rh), y1 - py)), max(0.0, min(float(rh), y2 - py))
            mask = None
            if p["mask"] is not None:
                mask = np.asarray(p["mask"][py:py + rh, px:px + rw], dtype=bool)
                if not mask.any():
                    continue
            elif x2 <= x1 or y2 <= y1:
                continue
            out.append({"xyxy": (x1, y1, x2, y2), "score": p["score"], "class_id": p["class_id"], "mask": mask})
        return out

    if mode == "tile2x1":
        boxes = tile2x1_boxes(w, h, float(cfg.get("overlap", 0.12)))
        if len(boxes) == 1:
            return unpack(net.predict(rgb, threshold=confidence))
        tiles = [rgb[y0:y1, x0:x1].copy() for x0, y0, x1, y1 in boxes]
        dets = net.predict(tiles, threshold=confidence)
        if not isinstance(dets, list):
            dets = [dets]
        if seg:
            tile_preds = [(box, [{"mask": p["mask"], "score": p["score"], "class_id": p["class_id"]}
                                 for p in unpack(det) if p["mask"] is not None])
                          for box, det in zip(boxes, dets)]
            out = []
            for m in merge_tile_masks(tile_preds, h, w):
                ys, xs = np.where(m["mask"])
                if len(xs) == 0:
                    continue
                out.append({"xyxy": (float(xs.min()), float(ys.min()), float(xs.max()), float(ys.max())),
                            "score": m["score"], "class_id": m["class_id"], "mask": m["mask"]})
            return out
        out = []
        for (x0, y0, _, _), det in zip(boxes, dets):
            for p in unpack(det):
                x1, y1, x2, y2 = p["xyxy"]
                out.append({"xyxy": (x1 + x0, y1 + y0, x2 + x0, y2 + y0),
                            "score": p["score"], "class_id": p["class_id"], "mask": None})
        return out

    return unpack(net.predict(rgb, threshold=confidence))


def load_model(model: dict, sam: bool | None = None):
    """Any RF-DETR model from the model folder (detector_models.read dict); predict(BGR crop, confidence)
    -> detections in crop pixels. Seg models give "polygon" from their own masks; box models get SAM2's
    outline when model["sam"] (or `sam`, if given) is set, else polygon None. The crop is turned
    model["rotate"] degrees clockwise and preprocessed per model["preprocess"] (robot.json), then boxes
    and outlines are turned back."""
    import rfdetr  # slow import (torch)

    names, rotate, seg = model["classes"], model["rotate"], model["seg"]
    preprocess = model.get("preprocess") or {"mode": "stretch"}
    use_sam = model["sam"] if sam is None else (sam and not seg)
    res_eff = int(model.get("resolution") or 312)
    trt_engine = Path(model["path"]) / "model_fp16.engine"
    if seg and not use_sam and preprocess.get("mode", "stretch") == "stretch" and trt_engine.exists() and torch_device() == "cuda":
        try:
            import trt_rfdetr
            trt_runner = trt_rfdetr.TrtRFDETRSeg(trt_engine, num_classes=len(names), resolution=res_eff)
            print(f"model {model['name']}: TensorRT FP16 engine loaded ({trt_engine.name})", flush=True)

            def predict_trt(frame: np.ndarray, confidence: float) -> list[dict]:
                height, width = frame.shape[:2]
                turned = cv2.rotate(frame, TURNS[rotate]) if rotate else frame
                th, tw = turned.shape[:2]
                det_scale = 1.0
                if max(th, tw) > res_eff:
                    det_scale = res_eff / float(max(th, tw))
                    turned = cv2.resize(turned, (max(1, int(round(tw * det_scale))), max(1, int(round(th * det_scale)))),
                                        interpolation=cv2.INTER_AREA)
                rgb = cv2.cvtColor(turned, cv2.COLOR_BGR2RGB)
                raw = trt_runner.predict_raw(rgb, confidence)
                inv = 1.0 / det_scale
                preds = []
                for item in raw:
                    x1, y1, x2, y2 = item["xyxy"]
                    conf, c, mask = item["score"], item["class_id"], item["mask"]
                    poly = None if mask is None else mask_outline(mask)
                    if poly is not None:
                        if det_scale != 1.0:
                            poly = poly * inv
                        poly = unrotate_points(poly, rotate, width, height)
                        (bx1, by1), (bx2, by2) = poly.min(0), poly.max(0)
                    else:
                        if det_scale != 1.0:
                            x1, y1, x2, y2 = x1 * inv, y1 * inv, x2 * inv, y2 * inv
                        corners = unrotate_points(np.array([[x1, y1], [x2, y2]], np.float32), rotate, width, height)
                        (bx1, by1), (bx2, by2) = corners.min(0), corners.max(0)
                    preds.append({"x": float(bx1 + bx2) / 2, "y": float(by1 + by2) / 2,
                                  "width": float(bx2 - bx1), "height": float(by2 - by1),
                                  "confidence": float(conf), "class": names[int(c)] if 0 <= int(c) < len(names) else names[0],
                                  "polygon": poly})
                return preds

            return predict_trt, model["name"] + " [TRT-FP16]"
        except Exception as exc:
            print(f"model {model['name']}: TensorRT load failed ({exc}), falling back to PyTorch", flush=True)
    kwargs = {"pretrain_weights": str(Path(model["path"]) / "weights.pth"), "num_classes": len(names)}
    if model["resolution"]:
        kwargs["resolution"] = model["resolution"]
    net = getattr(rfdetr, model["cls"])(**kwargs)
    runner = net
    opt = model.get("optimize")
    if opt and torch_device() == "cuda" and hasattr(net, "inference"):
        bs = 2 if preprocess.get("mode") == "tile2x1" else 1
        inf_kw = {"compile": bool(opt.get("compile", True)), "batch_size": bs, "dtype": opt.get("dtype", "float16")}
        if opt.get("backend"):
            inf_kw["compile_backend"] = opt["backend"]
        try:
            runner = net.inference(**inf_kw)
            net = None
            import torch
            torch.cuda.empty_cache()
            print(f"model {model['name']}: optimized ({inf_kw['dtype']}, compile={inf_kw['compile']}, batch={bs})", flush=True)
        except Exception as exc:
            print(f"model {model['name']}: optimize failed ({exc}), falling back to eager", flush=True)
            runner = net
    use_sam = model["sam"] if sam is None else (sam and not seg)
    outline = load_sam() if use_sam else None

    res_eff = int(model.get("resolution") or 312)
    det_max_side = int(res_eff * (2.0 if preprocess.get("mode") == "tile2x1" else 1.0))
    det_max_side = max(640, det_max_side)

    def predict(frame: np.ndarray, confidence: float) -> list[dict]:
        height, width = frame.shape[:2]
        turned = cv2.rotate(frame, TURNS[rotate]) if rotate else frame
        th, tw = turned.shape[:2]
        det_scale = 1.0
        if seg and not use_sam and max(th, tw) > det_max_side:
            det_scale = det_max_side / float(max(th, tw))
            turned = cv2.resize(turned, (max(1, int(round(tw * det_scale))), max(1, int(round(th * det_scale)))),
                                interpolation=cv2.INTER_AREA)
        rgb = cv2.cvtColor(turned, cv2.COLOR_BGR2RGB)
        raw = run_rfdetr_preprocessed(runner, rgb, confidence, seg, preprocess)
        inv = 1.0 / det_scale
        preds = []
        for item in raw:
            x1, y1, x2, y2 = item["xyxy"]
            conf, c, mask = item["score"], item["class_id"], item["mask"]
            poly = None if mask is None else mask_outline(mask)
            if poly is not None:
                if det_scale != 1.0:
                    poly = poly * inv
                poly = unrotate_points(poly, rotate, width, height)
                (bx1, by1), (bx2, by2) = poly.min(0), poly.max(0)
            else:
                if det_scale != 1.0:
                    x1, y1, x2, y2 = x1 * inv, y1 * inv, x2 * inv, y2 * inv
                corners = unrotate_points(np.array([[x1, y1], [x2, y2]], np.float32), rotate, width, height)
                (bx1, by1), (bx2, by2) = corners.min(0), corners.max(0)
            preds.append({"x": float(bx1 + bx2) / 2, "y": float(by1 + by2) / 2,
                          "width": float(bx2 - bx1), "height": float(by2 - by1),
                          "confidence": float(conf), "class": names[int(c)] if 0 <= int(c) < len(names) else names[0],
                          "polygon": poly})
        return outline(frame, preds) if outline else preds

    return predict, model["name"] + ("+sam2.1_t" if use_sam else "")


def load_rfdetr(weights: Path = RFDETR_WEIGHTS, sam: bool = True):
    """The box model in weights' folder (RF-DETR trial 6 by default); with `sam`, SAM2 outlines its boxes."""
    import detector_models
    return load_model(detector_models.read(weights.parent), sam=sam)


def seg_from_rotated(mask: np.ndarray, height: int) -> np.ndarray | None:
    """Outline (crop pixels) of a mask predicted on the crop turned 90 deg clockwise; `height` = the crop's height."""
    poly = mask_outline(mask)
    return None if poly is None else unrotate_points(poly, 90, 0, height)


def load_seg(weights: Path = SEG_WEIGHTS):
    """RF-DETR Seg Nano (Roboflow, trained on Orbbec belt crops with the belt running up the picture).
    The belt now runs across the picture (2026-11-26), so the crop is turned 90 deg clockwise for it
    (its robot.json says so; forced here for a folder without one)."""
    import detector_models
    model = detector_models.read(weights.parent)
    if not (weights.parent / "robot.json").exists():
        model.update(rotate=90, confidence=SEG_CONFIDENCE)
    return load_model(model)


def torch_device() -> str:
    try:
        import torch
    except Exception:
        return "cpu"
    if torch.cuda.is_available():
        return "cuda"
    mps = getattr(torch.backends, "mps", None)
    if mps is not None and mps.is_available():
        return "mps"
    return "cpu"


def ensure_yoloe_weights() -> str:
    """Use the local file, or download Ultralytics' yoloe-26l-seg.pt on first run."""
    if YOLOE_WEIGHTS.exists():
        return str(YOLOE_WEIGHTS)
    YOLOE_WEIGHTS.parent.mkdir(parents=True, exist_ok=True)
    from ultralytics import YOLOE

    YOLOE("yoloe-26l-seg.pt")
    downloaded = Path("yoloe-26l-seg.pt")
    if downloaded.exists():
        downloaded.replace(YOLOE_WEIGHTS)
    if not YOLOE_WEIGHTS.exists():
        raise RuntimeError("Could not download yoloe-26l-seg.pt")
    return str(YOLOE_WEIGHTS)


def load_cutlery():
    """YOLOE-26l prompted with cutlery words. It is not limited to COCO tableware photos."""
    from ultralytics import YOLOE

    device = torch_device()
    model = YOLOE(ensure_yoloe_weights())
    model.set_classes(CUTLERY_PROMPTS, model.get_text_pe(CUTLERY_PROMPTS))

    def predict(frame: np.ndarray, confidence: float) -> list[dict]:
        result = model.predict(frame, conf=confidence, imgsz=640, agnostic_nms=True, verbose=False, device=device)[0]
        found = []
        if result.boxes is None:
            return found
        outlines = result.masks.xy if result.masks is not None else [None] * len(result.boxes)
        for box, outline in zip(result.boxes, outlines):
            name = result.names[int(box.cls[0])]
            x1, y1, x2, y2 = (float(v) for v in box.xyxy[0].tolist())
            found.append({
                "x": (x1 + x2) / 2,
                "y": (y1 + y2) / 2,
                "width": x2 - x1,
                "height": y2 - y1,
                "confidence": float(box.conf[0]),
                "class": str(name),
                "polygon": None if outline is None or len(outline) < 3 else np.asarray(outline, np.float32),
            })
        return found

    return predict, "yoloe-26l-fork-knife-spoon-cutlery"


def calibrate(data: dict) -> str:
    """One step of the checkerboard calibration. Returns a message; raises ValueError."""
    global _views, _flash
    action = data.get("action")
    with _lock:
        raw, clean = _raw_frame, _clean_frame
    if action == "capture_view":
        if raw is None:
            raise ValueError("no camera frame yet")
        corners = calibration.find_corners(raw)
        if corners is None:
            raise ValueError("No checkerboard found. The whole board has to be visible and sharp.")
        with _lock:
            _views.append(corners)
            _flash = (corners, time.time() + 1.5)
            _status["lens_views"] = len(_views)
            lens_was_set = _status["lens"] is not None
        if lens_was_set:
            # New views are in raw pixels, so show the raw camera while collecting them.
            apply_settings({"lens": None, "calibration": None})
            return f"View {len(_views)} captured. The old lens and belt calibration were removed."
        return f"View {len(_views)} captured"
    if action == "clear_views":
        with _lock:
            _views = []
            _status["lens_views"] = 0
        return "Views cleared"
    if action == "compute_lens":
        if raw is None:
            raise ValueError("no camera frame yet")
        with _lock:
            views = list(_views)
        lens = calibration.calibrate_lens(views, (raw.shape[1], raw.shape[0]))
        # The belt calibration was measured in the old pixels, so it has to be redone.
        apply_settings({"lens": lens, "calibration": None})
        with _lock:
            _views = []
            _status["lens_views"] = 0
        quality = "good" if lens["rms"] < 0.5 else "usable" if lens["rms"] < 1.0 else "poor, capture again"
        return f"Lens set from {lens['views']} views. Reprojection error {lens['rms']:.2f} px ({quality}). Now set the belt plane."
    if action == "remove_lens":
        apply_settings({"lens": None, "calibration": None})
        return "Lens removed. Belt calibration reset to the placeholder."
    if action == "belt_from_board":
        if clean is None:
            raise ValueError("no camera frame yet")
        corners = calibration.find_corners(clean)
        if corners is None:
            raise ValueError("No checkerboard found on the belt. The whole board has to be visible.")
        square = float(data.get("square_mm", calibration.SQUARE_MM))
        plane = calibration.belt_plane(corners, square, data.get("travel", "down"), data.get("zero_side", "left"), float(data.get("edge_offset_mm", 0)))
        apply_settings({"calibration": plane})
        with _lock:
            _flash = (corners, time.time() + 1.5)
        error = belt_tracker.to_belt_mm(corners) - np.float32(plane["belt_mm"])
        return f"Belt plane set from {len(corners)} corners. Fit error {float(np.abs(error).mean()):.2f} mm on the board."
    raise ValueError(f"unknown calibration action {action!r}")



def _load_robot_cal() -> robot_calibration.RobotCal | None:
    """Cached RobotCal that reloads automatically whenever robot_cal.json changes."""
    global _robot_cal_cache
    path = robot_calibration.CAL_FILE
    try:
        mtime = path.stat().st_mtime
    except OSError:
        _robot_cal_cache = (None, None)
        return None
    if _robot_cal_cache[0] == mtime and _robot_cal_cache[1] is not None:
        return _robot_cal_cache[1]
    cal = robot_calibration.RobotCal.load(path)
    _robot_cal_cache = (mtime, cal)
    return cal


def _screen_dir(v: np.ndarray) -> str:
    du, dv = float(v[0]), float(v[1])
    if abs(du) >= abs(dv):
        return "RIGHT" if du >= 0 else "LEFT"
    return "DOWN" if dv >= 0 else "UP"


def robot_pose_geometry(pose: dict, width: int, height: int, cal: robot_calibration.RobotCal | None = None) -> dict:
    """Map a robot pose/jog into camera pixels and axis directions using robot_cal.json + belt homography."""
    cal = cal if cal is not None else _load_robot_cal()
    out: dict = {"has_cal": cal is not None, "active": bool(pose and pose.get("active"))}
    if cal is None or not pose:
        return out
    bc = belt_tracker.to_belt_mm([[width / 2.0, height / 2.0]])[0]
    rc_xy = cal.to_robot(float(bc[0]), float(bc[1]))
    p_c = belt_tracker.to_pixels([cal.to_belt(float(rc_xy[0]), float(rc_xy[1]))])[0]
    p_xp = belt_tracker.to_pixels([cal.to_belt(float(rc_xy[0]) + 50.0, float(rc_xy[1]))])[0]
    p_yp = belt_tracker.to_pixels([cal.to_belt(float(rc_xy[0]), float(rc_xy[1]) + 50.0)])[0]
    vx = p_xp - p_c
    vy = p_yp - p_c
    nx = float(np.hypot(*vx))
    ny = float(np.hypot(*vy))
    ux = (vx / nx) if nx >= 1e-3 else np.array([1.0, 0.0], np.float32)
    uy = (vy / ny) if ny >= 1e-3 else np.array([0.0, -1.0], np.float32)
    out["ux"] = [float(ux[0]), float(ux[1])]
    out["uy"] = [float(uy[0]), float(uy[1])]

    pos = pose.get("pos")
    if pos is not None:
        rx, ry, rz = float(pos[0]), float(pos[1]), float(pos[2])
        belt = cal.to_belt(rx, ry)
        px = belt_tracker.to_pixels([belt])[0]
        out["belt"] = [round(float(belt[0]), 1), round(float(belt[1]), 1)]
        out["px"] = [round(float(px[0]), 1), round(float(px[1]), 1)]
        out["on_frame"] = bool(8 <= px[0] <= width - 8 and 48 <= px[1] <= height - 8)
    from_pos = pose.get("from_pos")
    if from_pos is not None:
        f_belt = cal.to_belt(float(from_pos[0]), float(from_pos[1]))
        f_px = belt_tracker.to_pixels([f_belt])[0]
        out["from_px"] = [round(float(f_px[0]), 1), round(float(f_px[1]), 1)]
        out["from_on_frame"] = bool(8 <= f_px[0] <= width - 8 and 48 <= f_px[1] <= height - 8)

    axis, direction = pose.get("axis"), pose.get("dir")
    if axis in ("x", "y", "z") and direction in (-1, 1):
        out["axis_label"] = f"{axis.upper()}{'+' if direction > 0 else '-'}"
        if axis in ("x", "y"):
            mv = (ux if axis == "x" else uy) * float(direction)
            out["move_vec"] = [float(mv[0]), float(mv[1])]
            out["screen_dir"] = _screen_dir(mv)
            db = cal.to_belt(10.0 * direction if axis == "x" else 0.0,
                             10.0 * direction if axis == "y" else 0.0) - cal.to_belt(0.0, 0.0)
            if abs(float(db[0])) >= abs(float(db[1])):
                out["belt_dir"] = f"belt {'+' if db[0] >= 0 else '-'}x"
            else:
                out["belt_dir"] = f"belt {'+' if db[1] >= 0 else '-'}y"
        else:
            out["screen_dir"] = "UP" if direction > 0 else "DOWN"
            out["belt_dir"] = "away from belt" if direction > 0 else "toward belt"
    return out


def set_robot_pose(data: dict) -> dict:
    """POST /robot_pose: update (or clear) the live robot coordinate check overlay."""
    global _robot_pose
    if not data or data.get("clear") or data.get("active") is False:
        with _lock:
            _robot_pose = None
        return {"active": False}
    pos = data.get("pos")
    from_pos = data.get("from_pos")
    axis = data.get("axis") if data.get("axis") in ("x", "y", "z") else None
    raw_dir = data.get("dir")
    direction = (1 if int(raw_dir) > 0 else -1) if raw_dir in (-1, 1) else None
    step = float(data["step"]) if data.get("step") is not None else None
    pose = {
        "active": True,
        "pos": [float(v) for v in pos[:3]] if pos is not None else None,
        "from_pos": [float(v) for v in from_pos[:3]] if from_pos is not None else None,
        "axis": axis,
        "dir": direction,
        "step": step,
        "updated": time.time(),
    }
    with _lock:
        _robot_pose = pose
        w, h = (_status.get("frame") or [VIEW_WIDTH, 400])[:2]
    return dict(pose, geometry=robot_pose_geometry(pose, int(w), int(h)))


def _put_outlined(image: np.ndarray, text: str, org: tuple[int, int], scale: float, color: tuple[int, int, int], thickness: int = 2) -> None:
    cv2.putText(image, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), thickness + 2, cv2.LINE_AA)
    cv2.putText(image, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, thickness, cv2.LINE_AA)


def draw_robot_overlay(image: np.ndarray, pose: dict | None = None, cal: robot_calibration.RobotCal | None = None) -> None:
    """Draw robot coordinate-system compass, predicted robot location, and jog direction arrow on the camera image."""
    if pose is None:
        with _lock:
            pose = dict(_robot_pose) if _robot_pose is not None else None
    if not pose or not pose.get("active"):
        return
    h, w = image.shape[:2]
    geom = robot_pose_geometry(pose, w, h, cal=cal)

    # 1. Top dark translucent banner with move direction + coordinates
    bar_h = 46
    overlay = image.copy()
    cv2.rectangle(overlay, (0, 0), (w, bar_h), (14, 22, 18), -1)
    cv2.addWeighted(overlay, 0.78, image, 0.22, 0, image)

    axis_label = geom.get("axis_label")
    step = pose.get("step")
    step_txt = f" ({step:g} mm)" if step is not None else ""
    if not geom.get("has_cal"):
        line1 = "COORD CHECK: no robot_cal.json"
        line2 = "Run robot_calibration.py first"
    else:
        if axis_label:
            line1 = f"MOVE {axis_label}{step_txt} -> {geom.get('belt_dir', '')} ({geom.get('screen_dir', '')})"
        else:
            line1 = "COORD CHECK ON | Tap X+ X- Y+ Y- to verify direction"
        pos = pose.get("pos")
        if pos is not None and "belt" in geom:
            bx, by = geom["belt"]
            off = "" if geom.get("on_frame") else " [off-frame]"
            line2 = f"Robot X{pos[0]:.1f} Y{pos[1]:.1f} Z{pos[2]:.1f} | Belt x{bx:.0f} y{by:.0f} mm{off}"
        else:
            line2 = "Robot position unknown - press Home first"

    _put_outlined(image, line1, (10, 20), 0.52, (90, 255, 130) if axis_label else (240, 248, 242), 1)
    _put_outlined(image, line2, (10, 39), 0.44, (200, 225, 210), 1)

    if not geom.get("has_cal"):
        return

    ux = np.array(geom["ux"], np.float32)
    uy = np.array(geom["uy"], np.float32)

    # 2. Robot Axis Compass (bottom-left)
    box_x1, box_y1, box_x2, box_y2 = 8, max(bar_h + 6, h - 118), 132, h - 8
    ov2 = image.copy()
    cv2.rectangle(ov2, (box_x1, box_y1), (box_x2, box_y2), (14, 22, 18), -1)
    cv2.addWeighted(ov2, 0.72, image, 0.28, 0, image)
    cv2.rectangle(image, (box_x1, box_y1), (box_x2, box_y2), (80, 110, 95), 1)
    cx, cy = (box_x1 + box_x2) // 2, (box_y1 + box_y2) // 2
    r_len = 32.0
    arms = [
        ("X+", ux, (255, 220, 60)),
        ("X-", -ux, (150, 140, 90)),
        ("Y+", uy, (60, 210, 255)),
        ("Y-", -uy, (100, 145, 165)),
    ]
    for label, vec, col in arms:
        active_arm = (label == axis_label)
        color = (70, 255, 100) if active_arm else col
        thick = 3 if active_arm else (2 if label.endswith("+") else 1)
        tip = (int(round(cx + vec[0] * r_len)), int(round(cy + vec[1] * r_len)))
        cv2.arrowedLine(image, (cx, cy), tip, color, thick, cv2.LINE_AA, tipLength=0.28)
        lx = int(round(cx + vec[0] * (r_len + 13))) - 9
        ly = int(round(cy + vec[1] * (r_len + 13))) + 4
        lx = max(box_x1 + 2, min(box_x2 - 22, lx))
        ly = max(box_y1 + 13, min(box_y2 - 4, ly))
        _put_outlined(image, label, (lx, ly), 0.42 if active_arm else 0.36, color, 1)

    # 3. Predicted Robot Position crosshair (or edge pointer if off-frame)
    pos = pose.get("pos")
    if pos is not None and "px" in geom:
        pu, pv = geom["px"]
        if geom.get("on_frame"):
            ix, iy = int(round(pu)), int(round(pv))
            cv2.circle(image, (ix, iy), 11, (0, 0, 0), 4, cv2.LINE_AA)
            cv2.circle(image, (ix, iy), 11, (255, 90, 255), 2, cv2.LINE_AA)
            cv2.line(image, (ix - 16, iy), (ix + 16, iy), (255, 90, 255), 2, cv2.LINE_AA)
            cv2.line(image, (ix, iy - 16), (ix, iy + 16), (255, 90, 255), 2, cv2.LINE_AA)
            _put_outlined(image, f"R({pos[0]:.0f},{pos[1]:.0f})", (min(w - 110, ix + 14), max(bar_h + 16, iy - 8)), 0.45, (255, 150, 255), 1)
        else:
            dv = np.array([pu - w / 2.0, pv - h / 2.0], np.float32)
            dn = float(np.hypot(*dv))
            if dn >= 1.0:
                dv /= dn
                # Place an edge pointer near the border pointing toward where the robot is thought to be
                tx = (w / 2.0 - 24) / abs(dv[0]) if abs(dv[0]) > 1e-3 else 1e9
                ty = ((h - bar_h) / 2.0 - 24) / abs(dv[1]) if abs(dv[1]) > 1e-3 else 1e9
                t_edge = min(tx, ty)
                ex = int(round(w / 2.0 + dv[0] * t_edge))
                ey = int(round((h + bar_h) / 2.0 + dv[1] * t_edge))
                sx = int(round(ex - dv[0] * 34))
                sy = int(round(ey - dv[1] * 34))
                cv2.arrowedLine(image, (sx, sy), (ex, ey), (0, 0, 0), 5, cv2.LINE_AA, tipLength=0.35)
                cv2.arrowedLine(image, (sx, sy), (ex, ey), (255, 110, 255), 2, cv2.LINE_AA, tipLength=0.35)
                lx = max(140, min(w - 135, sx - 25))
                ly = max(bar_h + 18, min(h - 14, sy - 8))
                _put_outlined(image, f"Robot({pos[0]:.0f},{pos[1]:.0f})", (lx, ly), 0.44, (255, 150, 255), 1)

    # 4. Big Movement Direction Arrow ("where it thinks the robot is moving towards" + X+/X-/Y+/Y-)
    if axis_label and pose.get("axis") in ("x", "y") and "move_vec" in geom:
        mv = np.array(geom["move_vec"], np.float32)
        if geom.get("from_on_frame") and "from_px" in geom:
            ax, ay = geom["from_px"]
            end_x, end_y = geom["px"]
            dist = float(np.hypot(end_x - ax, end_y - ay))
            arrow_len = max(80.0, dist)
        elif geom.get("on_frame") and "px" in geom:
            ax, ay = geom["px"]
            arrow_len = 80.0
        else:
            ax, ay = w * 0.55, (h + bar_h) * 0.52
            arrow_len = 90.0
        p1 = (int(round(ax)), int(round(ay)))
        p2 = (
            int(round(max(18, min(w - 18, ax + mv[0] * arrow_len)))),
            int(round(max(bar_h + 18, min(h - 18, ay + mv[1] * arrow_len)))),
        )
        cv2.arrowedLine(image, p1, p2, (0, 0, 0), 7, cv2.LINE_AA, tipLength=0.28)
        cv2.arrowedLine(image, p1, p2, (70, 255, 100), 3, cv2.LINE_AA, tipLength=0.28)
        tag = f"Robot {axis_label}"
        (tw, th), _ = cv2.getTextSize(tag, cv2.FONT_HERSHEY_SIMPLEX, 0.72, 2)
        tx = int(round(max(12, min(w - tw - 16, p2[0] + (10 if mv[0] >= 0 else -tw - 14)))))
        ty = int(round(max(bar_h + th + 12, min(h - 14, p2[1] + (th + 6 if mv[1] >= 0 else -10)))))
        cv2.rectangle(image, (tx - 6, ty - th - 6), (tx + tw + 6, ty + 6), (14, 22, 18), -1)
        cv2.rectangle(image, (tx - 6, ty - th - 6), (tx + tw + 6, ty + 6), (70, 255, 100), 2)
        cv2.putText(image, tag, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (70, 255, 100), 2, cv2.LINE_AA)
    elif axis_label and pose.get("axis") == "z":
        cx2, cy2 = int(w * 0.55), int((h + bar_h) * 0.52)
        dy = -45 if pose.get("dir", 1) > 0 else 45
        cv2.arrowedLine(image, (cx2, cy2 - dy // 2), (cx2, cy2 + dy // 2), (0, 0, 0), 7, cv2.LINE_AA, tipLength=0.35)
        cv2.arrowedLine(image, (cx2, cy2 - dy // 2), (cx2, cy2 + dy // 2), (70, 255, 100), 3, cv2.LINE_AA, tipLength=0.35)
        _put_outlined(image, f"Robot {axis_label} ({geom.get('screen_dir', '')})", (cx2 + 16, cy2 + 6), 0.65, (70, 255, 100), 2)


def draw_calibration(image: np.ndarray) -> None:
    """Captured lens views as outlines, and the corners just found."""
    with _lock:
        views, flash = list(_views), _flash
    for corners in views:
        hull = cv2.convexHull(np.int32(np.round(corners)))
        cv2.polylines(image, [hull], True, (0, 200, 255), 1, cv2.LINE_AA)
    if flash is not None and time.time() < flash[1]:
        cv2.drawChessboardCorners(image, calibration.PATTERN, flash[0].reshape(-1, 1, 2), True)


_exit_on_camera_loss = False   # --exit-on-camera-loss (live_watch.sh restarts it)
CAMERA_LOSS_EXIT_S = 5.0       # the placeholder stays on the page this long before the exit


def camera_lost() -> None:
    """With --exit-on-camera-loss: end the process (exit code 3) after CAMERA_LOSS_EXIT_S, so the
    watcher starts it again and the camera is reopened (at boot it may not be there yet)."""
    if _exit_on_camera_loss:
        print(f"camera lost: exiting in {CAMERA_LOSS_EXIT_S:.0f} s", flush=True)
        time.sleep(CAMERA_LOSS_EXIT_S)
        os._exit(3)


def run_video(source: str, model_id: str, predict, title: str, note: str, camera_size=CAMERA_SIZE, recorder=None,
              rotate180: bool = False, max_fps: float = 0.0) -> None:
    """The camera/detector/tracker loop. `recorder` (pick_record.Recorder, from --record) gets every frame;
    `rotate180` turns each frame before anything else sees it."""
    global _raw_frame, _clean_frame
    belt_tracker.reset()
    with _lock:
        _status["model_id"] = model_id
    publish(placeholder("Opening video…"), ready=False, message="Opening video", source=source, model_id=model_id)
    try:
        cap = open_capture(source, camera_size)
    except Exception as exc:
        publish(placeholder(str(exc)), ready=False, message=str(exc), source=source, model_id=model_id)
        print(exc, flush=True)
        camera_lost()
        return

    loop = not is_camera(source)
    last_tick = time.perf_counter()
    frames = 0
    fps = 0.0
    print(f"model {model_id} ready, source {source}", flush=True)
    frame_size = None
    depth_hmap = None
    lens, undistorter, full_undistorter = None, None, None
    grabber = None if loop else LatestFrame(cap)
    seq = 0
    while True:
        loop_t0 = time.perf_counter()
        if grabber is None:
            ok, full = cap.read()
            depth_mm = getattr(cap, "last_depth_mm", None) if ok else None
            stamp = time.time()
        else:
            ok, full, stamp, seq = grabber.read(seq)
            depth_mm = grabber.depth if ok else None
        if not ok:
            if not loop:
                publish(placeholder("Camera stopped producing frames."), ready=False, message="Camera ended", source=source, model_id=model_id)
                camera_lost()
                break
            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            continue
        if rotate180:
            full = cv2.rotate(full, cv2.ROTATE_180)
        frame, scale = view_of(full)
        captured = stamp - belt_tracker.CAMERA_LATENCY_S
        with _lock:
            _raw_frame = frame
            if _status["lens"] is not lens:
                lens = _status["lens"]
                undistorter = calibration.Undistorter(lens) if lens else None
                full_undistorter = None
        if undistorter is not None:
            if undistorter.size == (frame.shape[1], frame.shape[0]):
                frame = undistorter.apply(frame)
                if full_undistorter is None or full_undistorter.size != (full.shape[1], full.shape[0]):
                    full_undistorter = calibration.Undistorter(lens, scale)
            else:
                print("lens calibration is for another resolution; not undistorting", flush=True)
                undistorter = None
        with _lock:
            _clean_frame = frame
        if frame_size != (frame.shape[1], frame.shape[0]):
            frame_size = (frame.shape[1], frame.shape[0])
            belt_tracker.configure_camera(*frame_size)
            depth_hmap = depth_grip.DepthHeightMap.from_reference(view_size=frame_size)
            if depth_hmap is not None:
                print(f"depth height map active (ref {depth_hmap.source}, view {frame_size})", flush=True)
        with _lock:
            confidence = float(_status["confidence"])
            grid = bool(_status["grid"])
            crop = clamp_crop(_status["crop"], frame.shape[1], frame.shape[0])
        x1, y1, x2, y2 = crop or (0, 0, frame.shape[1], frame.shape[0])
        # The detector gets the full-resolution crop; with a lens calibration the full frame is
        # undistorted with the same lens scaled up (full_undistorter), so it matches the view.
        source_frame, k = (full_undistorter.apply(full), scale) if undistorter is not None else (full, scale)
        _frames.offer(source_frame, stamp, k)
        hx1, hy1, hx2, hy2 = (int(round(v * k)) for v in (x1, y1, x2, y2))
        started = time.perf_counter()
        try:
            preds = drop_contained([
                shift(pred, hx1, hy1, k)
                for pred in predict(np.ascontiguousarray(source_frame[hy1:hy2, hx1:hx2]), confidence)
            ])
        except Exception as exc:
            publish(placeholder(str(exc)), ready=False, message=str(exc), source=source, model_id=model_id)
            print(f"predict failed: {exc}", flush=True)
            return
        infer_ms = (time.perf_counter() - started) * 1000
        frames += 1
        now = time.perf_counter()
        elapsed = now - last_tick
        if elapsed >= 0.5:
            fps = frames / elapsed
            frames = 0
            last_tick = now
        camera = draw(frame, preds, infer_ms, crop)
        draw_calibration(camera)
        draw_robot_overlay(camera)
        image = extend_for_prediction(camera)
        clean = clean_view(frame, preds, crop)
        whole = drop_edge_cut(preds, (x1, y1, x2, y2), belt_tracker.travel_direction())
        height_map = depth_hmap.height_mm(depth_mm) if (depth_hmap is not None and depth_mm is not None) else None
        info = belt_tracker.annotate(image, captured, whole, grid, height_map=height_map)
        belt_tracker.draw_grips_on(clean, info)
        draw_robot_overlay(clean)
        if recorder is not None:
            recorder.add(source_frame, (hx1, hy1, hx2, hy2), k, whole, info, captured)
        speed = info["speed"]
        picks_payload = sorted(
            (
                {
                    "id": track_id,
                    "t_pick": round(plan["t_pick"], 3),
                    **({"center_t_pick": round(plan["center_t_pick"], 3)} if "center_t_pick" in plan else {}),
                    "y_mm": round(plan["y_mm"], 1),
                    "angle_deg": None if plan.get("angle_deg") is None else round(plan["angle_deg"], 1),
                    **{k: (round(v, 1) if isinstance(v, float) else v)
                       for k, v in plan.items() if k in ("grip_status", "width_mm", "thin", "detections", "area_mm2", "length_mm", "obj_length_mm", "obj_width_mm", "depth_kind", "land_max_mm", "max_stone_mm", "heavy_side", "center_y_mm")},
                    **({"conf": round(plan["conf"], 2)} if "conf" in plan else {}),
                }
                for track_id, plan in info["plan"].items()
            ),
            key=lambda pick: pick["t_pick"],
        )
        if _sort_rec.recording:
            _sort_rec.add_frame(
                source_frame,
                clean,
                {
                    "t": round(captured, 3),
                    "model_id": model_id,
                    "confidence": round(confidence, 3),
                    "infer_ms": round(infer_ms, 1),
                    "belt_speed_mm_s": None if speed is None else round(speed, 1),
                    "pick_line_mm": round(belt_tracker.PICK_LINE_MM, 1),
                    "detections": preds,
                    "tracks": [
                        {
                            "id": tr["id"], "seen": tr["seen"], "trusted": tr["trusted"],
                            "x_mm": round(tr["x_mm"], 1), "y_mm": round(tr["y_mm"], 1),
                            "area_mm2": round(tr["area_mm2"], 1) if tr.get("area_mm2") is not None else None,
                            "grip": tr.get("grip"),
                        }
                        for tr in info["tracks"]
                    ],
                    "picks": picks_payload,
                },
            )
        publish(
            image,
            clean=clean,
            ready=True,
            message="Live",
            detections=len(preds),
            infer_ms=round(infer_ms, 1),
            fps=round(fps, 1),
            source="camera" if is_camera(source) else source,
            model_id=model_id,
            title=title,
            note=note,
            belt_speed_mm_s=None if speed is None else round(speed, 1),
            tracks=sum(1 for track in info["tracks"] if track["trusted"]),
            objects_total=belt_tracker.promoted_total,
            frame=[frame.shape[1], frame.shape[0]],
            camera=[full.shape[1], full.shape[0]],
            canvas=[image.shape[1], image.shape[0]],
            speed_source=info["source"],
            pick_line_mm=round(belt_tracker.PICK_LINE_MM, 1),
            picks=picks_payload,
            previews=[
                {
                    "y_mm": round(p["y_mm"], 1),
                    "x_mm": round(p["x_mm"], 1),
                    "in_s": None if p["in_s"] is None else round(p["in_s"], 2),
                    "angle_deg": round(p["pose"]["angle_deg"], 1) if p["pose"] and p["pose"]["elongation"] >= belt_tracker.MIN_ELONGATION else None,
                }
                for p in info["previews"]
            ],
        )
        if max_fps > 0:
            rem = (1.0 / max_fps) - (time.perf_counter() - loop_t0)
            if rem > 0.002:
                time.sleep(rem)


PAGE = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Cutlery — live</title>
<style>
  :root { color-scheme: dark; font-family: system-ui, sans-serif; }
  body { margin: 0; background: #111; color: #eee; }
  header { display: flex; gap: 16px; align-items: center; padding: 12px 16px; background: #1c1c1c; border-bottom: 1px solid #333; }
  h1 { font-size: 16px; margin: 0; font-weight: 650; }
  main { padding: 16px; }
  .view { position: relative; width: fit-content; max-width: 100%; margin: 0 auto; touch-action: none; user-select: none; }
  img { display: block; max-width: 100%; max-height: calc(100vh - 210px); background: #000; border-radius: 8px; cursor: crosshair; }
  #sel { position: absolute; border: 2px dashed #00dcff; background: rgba(0, 220, 255, 0.12); pointer-events: none; }
  button { background: #2a2a2a; color: #eee; border: 1px solid #444; border-radius: 6px; padding: 5px 12px; font: inherit; cursor: pointer; }
  input[type=number] { width: 72px; background: #222; color: #eee; border: 1px solid #444; border-radius: 6px; padding: 4px 6px; font: inherit; }
  .dot { position: absolute; width: 10px; height: 10px; margin: -5px 0 0 -5px; border-radius: 50%; background: #ffc800; pointer-events: none; }
  .dot.measured { background: #00e676; }
  .dot span { position: absolute; left: 10px; top: -14px; color: #ffc800; font-weight: 700; }
  .pick { font-size: 18px; font-weight: 650; color: #ff5cff; margin: 10px 0; font-variant-numeric: tabular-nums; }
  .help { background: #2a2a1a; border: 1px solid #554; border-radius: 6px; padding: 8px 12px; max-width: 900px; }
  .cal { border: 1px solid #333; border-radius: 8px; padding: 8px 14px; margin: 12px 0; }
  .cal summary { cursor: pointer; font-weight: 650; }
  .cal h3 { font-size: 14px; margin: 14px 0 4px; }
  .cal p { margin: 6px 0; }
  a { color: #7cc7ff; }
  select { background: #222; color: #eee; border: 1px solid #444; border-radius: 6px; padding: 4px; font: inherit; }
  .key { display: inline-block; width: 11px; height: 11px; border-radius: 2px; vertical-align: -1px; margin-right: 5px; }
  .row { display: flex; gap: 18px; align-items: center; flex-wrap: wrap; margin: 12px 0; }
  .muted { color: #999; font-size: 13px; }
  input[type=range] { width: 220px; }
  code { color: #d5d5d5; }
</style>
</head>
<body>
<header>
  <h1 id="title">Cutlery</h1>
  <span id="state" class="muted">Connecting…</span>
</header>
<main>
  <div class="view" id="viewWrap">
    <img id="view" alt="Live detections" src="/stream" draggable="false">
    <div id="sel" hidden></div>
  </div>
  <div class="row">
    <span>Crop <span id="cropLabel" class="muted">full frame</span></span>
    <button id="clearCrop" type="button">Use full frame</button>
    <span class="muted">Drag on the camera image to set where detection runs.</span>
  </div>
  <div class="pick" id="pick">No pick planned</div>
  <div class="row">
    <label>Belt speed <input id="speed" type="number" min="1" step="1" placeholder="none"> mm/s</label>
    <span id="speedLabel" class="muted"></span>
    <label><input id="grid" type="checkbox"> Belt grid (100 mm)</label>
  </div>
  <div class="row">
    <label>Zero point to pick line <input id="pickDist" type="number" min="0" step="1"> mm</label>
    <button id="setZero" type="button">Set zero point</button>
    <button id="clearZero" type="button">Clear zero point</button>
    <span id="zeroLabel" class="muted"></span>
  </div>
  <div class="row">
    <button id="measure" type="button">Measure point</button>
    <span id="measureLabel" class="muted">Click points on the camera image to read their belt mm (for the robot calibration).</span>
  </div>
  <div class="row">
    <label><input id="beep" type="checkbox"> Beep at pick line</label>
    <label>Volume <input id="volume" type="range" min="0.05" max="1" step="0.05" value="1"></label>
    <button id="testBeep" type="button">Test beep</button>
  </div>
  <details class="cal" open>
    <summary>Calibration · lens <span id="lensLabel" class="muted"></span> · belt <span id="calLabel" class="muted"></span></summary>
    <p>Print the <a href="/checkerboard.pdf" target="_blank">checkerboard (A5)</a> at 100 % / actual size and tape it flat to stiff card.
      Measure one square with a ruler: <label><input id="square" type="number" value="20" step="0.1"> mm</label></p>
    <h3>1. Lens: removes the bending near the edges</h3>
    <p class="muted">Hold the board in view and press Capture. Do 10–20 views: centre, every corner and edge of the image, some tilted.
      The whole board has to be visible. Yellow outlines show where you have been.</p>
    <div class="row">
      <button id="capture" type="button">Capture view</button>
      <span id="viewsLabel" class="muted">0 views</span>
      <button id="computeLens" type="button">Compute lens</button>
      <button id="clearViews" type="button">Clear views</button>
      <button id="removeLens" type="button">Remove lens</button>
    </div>
    <h3>2. Belt: pixels to millimetres</h3>
    <p class="muted">Lay the board flat on the belt where objects pass, edges roughly along the belt. Do this after the lens.</p>
    <div class="row">
      <label>Belt moves <select id="travel"><option>down</option><option>up</option><option>right</option><option>left</option></select> in the image</label>
      <label>y = 0 at the belt edge on the image's <select id="zeroSide"><option>left</option><option>right</option><option>top</option><option>bottom</option></select></label>
      <label>Belt edge to printed pattern <input id="boardOff" type="number" value="0"> mm</label>
      <button id="beltBoard" type="button">Set belt from board</button>
    </div>
    <p id="calMsg" class="help" hidden></p>
    <h3>Or by hand: four corners of a sheet</h3>
    <div class="row">
      <label>Along belt <input id="calLen" type="number" value="100"> mm</label>
      <label>Across <input id="calWid" type="number" value="100"> mm</label>
      <label>Edge offset <input id="calOff" type="number" value="0"> mm</label>
      <button id="calStart" type="button">Click 4 corners</button>
      <button id="calReset" type="button">Use placeholder</button>
    </div>
    <p id="calHelp" class="help" hidden>
      Lay a sheet of known size flat on the belt (your 10 × 10 cm sheet, or A5 at 210 × 148 mm). Click its corners on the camera image in this order:
      <b>1</b> upstream corner on the reference edge side, <b>2</b> downstream on the same side,
      <b>3</b> downstream on the far side, <b>4</b> upstream on the far side.
      The reference edge is the belt edge the robot measures y from; edge offset is the distance from that belt edge to the sheet.
      <button id="calCancel" type="button">Cancel</button>
    </p>
  </details>
  <p class="muted">
    <span class="key" style="background:#00dcff"></span>detection crop ·
    <span class="key" style="background:#555"></span>camera, ignored ·
    <span class="key" style="background:#000;border:1px solid #555"></span>out of sight (prediction only) ·
    <span class="key" style="background:#ff00ff"></span>pick line and crossing point of each moving object ·
    <span class="key" style="background:#c878c8"></span>where a still object would cross ·
    <span class="key" style="background:#ffe600"></span>measured long axis; the bars at the pickup are the gripper fingers ·
    robot data as JSON at <code>/pick</code>
  </p>
  <div class="row">
    <label>Confidence <output id="confLabel">0.40</output></label>
    <input id="conf" type="range" min="0.05" max="0.95" step="0.05" value="0.40">
    <span id="stats" class="muted"></span>
  </div>
  <p id="note" class="muted"></p>
  <p class="muted">Model <code id="model"></code></p>
</main>
<script>
const conf = document.querySelector("#conf");
const confLabel = document.querySelector("#confLabel");
let synced = false;
conf.addEventListener("input", () => {
  confLabel.textContent = Number(conf.value).toFixed(2);
  send({confidence: Number(conf.value)});
});
const view = document.querySelector("#view");
const sel = document.querySelector("#sel");
let layout = null;  // {frame: [w, h], canvas: [w, h]} from /stats
let dragStart = null;
function toFrame(event) {
  const rect = view.getBoundingClientRect();
  const scale = layout.canvas[0] / rect.width;
  const x = Math.min(layout.frame[0], Math.max(0, (event.clientX - rect.left) * scale));
  const y = Math.min(layout.frame[1], Math.max(0, (event.clientY - rect.top) * scale));
  return {x, y, scale, rect};
}
function send(settings) {
  return fetch("/settings", {method: "POST", headers: {"Content-Type": "application/json"}, body: JSON.stringify(settings)});
}
function sendCrop(crop) {
  send({crop});
}
let calPoints = null;  // array while clicking calibration corners
const calHelp = document.querySelector("#calHelp");
function clearDots() {
  document.querySelectorAll(".dot:not(.measured)").forEach((dot) => dot.remove());
}
function endCalibration() {
  calPoints = null;
  calHelp.hidden = true;
  clearDots();
}
document.querySelector("#calStart").addEventListener("click", () => {
  clearDots();
  calPoints = [];
  calHelp.hidden = false;
});
document.querySelector("#calCancel").addEventListener("click", endCalibration);
document.querySelector("#calReset").addEventListener("click", () => send({calibration: null}));
function addCalPoint(point) {
  calPoints.push([Math.round(point.x * 10) / 10, Math.round(point.y * 10) / 10]);
  const viewRect = view.getBoundingClientRect();
  const wrapRect = view.parentElement.getBoundingClientRect();
  const dot = document.createElement("div");
  dot.className = "dot";
  dot.style.left = `${viewRect.left - wrapRect.left + point.x / point.scale}px`;
  dot.style.top = `${viewRect.top - wrapRect.top + point.y / point.scale}px`;
  dot.innerHTML = `<span>${calPoints.length}</span>`;
  view.parentElement.appendChild(dot);
  if (calPoints.length === 4) {
    const calibration = {
      pixel_pts: calPoints,
      length_mm: Number(document.querySelector("#calLen").value),
      width_mm: Number(document.querySelector("#calWid").value),
      edge_offset_mm: Number(document.querySelector("#calOff").value),
    };
    send({calibration}).then((res) => { if (!res.ok) alert("Calibration rejected"); });
    setTimeout(endCalibration, 600);
  }
}
const calMsg = document.querySelector("#calMsg");
async function calibrateStep(body) {
  calMsg.hidden = false;
  calMsg.textContent = "Working…";
  try {
    const res = await fetch("/calibrate", {method: "POST", headers: {"Content-Type": "application/json"}, body: JSON.stringify(body)});
    calMsg.textContent = (await res.json()).message;
  } catch (err) {
    calMsg.textContent = "Request failed";
  }
}
document.querySelector("#capture").addEventListener("click", () => calibrateStep({action: "capture_view"}));
document.querySelector("#computeLens").addEventListener("click", () => calibrateStep({action: "compute_lens"}));
document.querySelector("#clearViews").addEventListener("click", () => calibrateStep({action: "clear_views"}));
document.querySelector("#removeLens").addEventListener("click", () => calibrateStep({action: "remove_lens"}));
document.querySelector("#beltBoard").addEventListener("click", () => calibrateStep({
  action: "belt_from_board",
  square_mm: Number(document.querySelector("#square").value),
  travel: document.querySelector("#travel").value,
  zero_side: document.querySelector("#zeroSide").value,
  edge_offset_mm: Number(document.querySelector("#boardOff").value),
}));
const speedInput = document.querySelector("#speed");
speedInput.addEventListener("change", () => send({manual_speed: speedInput.value === "" ? null : Number(speedInput.value)}));
const pickDistInput = document.querySelector("#pickDist");
pickDistInput.addEventListener("change", () => send({pick_distance_mm: Number(pickDistInput.value)}));
// Zero point: the next click on the image sets it.
let pickingZero = false;
const zeroLabel = document.querySelector("#zeroLabel");
document.querySelector("#setZero").addEventListener("click", () => {
  pickingZero = true;
  zeroLabel.textContent = "Click the zero point on the camera image";
});
document.querySelector("#clearZero").addEventListener("click", () => send({pick_zero_px: null}));
// Measure point: while on, each click on the image shows that pixel's belt mm (and the
// server keeps the last one for robot_calibration.py at GET /point).
let measuring = false;
const measureBtn = document.querySelector("#measure");
const measureLabel = document.querySelector("#measureLabel");
measureBtn.addEventListener("click", () => {
  measuring = !measuring;
  measureBtn.textContent = measuring ? "Stop measuring" : "Measure point";
  if (measuring) measureLabel.textContent = "Click a point on the camera image";
  else document.querySelectorAll(".dot.measured").forEach((dot) => dot.remove());
});
async function measureAt(point) {
  const res = await fetch("/point", {method: "POST", headers: {"Content-Type": "application/json"},
    body: JSON.stringify({px: [point.x, point.y]})});
  if (!res.ok) { measureLabel.textContent = "Could not measure that point"; return; }
  const p = await res.json();
  const m = p.message;
  document.querySelectorAll(".dot.measured").forEach((dot) => dot.remove());
  const viewRect = view.getBoundingClientRect();
  const wrapRect = view.parentElement.getBoundingClientRect();
  const dot = document.createElement("div");
  dot.className = "dot measured";
  dot.style.left = `${viewRect.left - wrapRect.left + point.x / point.scale}px`;
  dot.style.top = `${viewRect.top - wrapRect.top + point.y / point.scale}px`;
  view.parentElement.appendChild(dot);
  measureLabel.textContent = `pixel ${m.px[0].toFixed(1)}, ${m.px[1].toFixed(1)} → belt x ${m.x_mm.toFixed(1)} mm, y ${m.y_mm.toFixed(1)} mm`;
}
const gridInput = document.querySelector("#grid");
gridInput.addEventListener("change", () => send({grid: gridInput.checked}));
view.addEventListener("pointerdown", (event) => {
  if (!layout) return;
  if (pickingZero) {
    const point = toFrame(event);
    pickingZero = false;
    send({pick_zero_px: [Math.round(point.x * 10) / 10, Math.round(point.y * 10) / 10]});
    event.preventDefault();
    return;
  }
  if (measuring) {
    measureAt(toFrame(event));
    event.preventDefault();
    return;
  }
  if (calPoints) {
    addCalPoint(toFrame(event));
    event.preventDefault();
    return;
  }
  dragStart = toFrame(event);
  view.setPointerCapture(event.pointerId);
  event.preventDefault();
});
view.addEventListener("pointermove", (event) => {
  if (!dragStart) return;
  const end = toFrame(event);
  const viewRect = view.getBoundingClientRect();
  const wrapRect = view.parentElement.getBoundingClientRect();
  sel.style.left = `${viewRect.left - wrapRect.left + Math.min(dragStart.x, end.x) / end.scale}px`;
  sel.style.top = `${viewRect.top - wrapRect.top + Math.min(dragStart.y, end.y) / end.scale}px`;
  sel.style.width = `${Math.abs(end.x - dragStart.x) / end.scale}px`;
  sel.style.height = `${Math.abs(end.y - dragStart.y) / end.scale}px`;
  sel.hidden = false;
});
view.addEventListener("pointerup", (event) => {
  if (!dragStart) return;
  const end = toFrame(event);
  const crop = [dragStart.x, dragStart.y, end.x, end.y].map(Math.round);
  dragStart = null;
  sel.hidden = true;
  if (Math.abs(crop[2] - crop[0]) >= 16 && Math.abs(crop[3] - crop[1]) >= 16) sendCrop(crop);
});
document.querySelector("#clearCrop").addEventListener("click", () => sendCrop(null));
// Beep when a moving object reaches the pick line. Each pick is scheduled on the audio clock and
// moved as its predicted time is refined; it beeps once. Browsers only allow sound after a click,
// so the audio starts when the box is ticked.
const beepInput = document.querySelector("#beep");
const volumeInput = document.querySelector("#volume");
let audio = null;
const beeps = new Map();  // pick id -> {osc, at (audio time), done}
function startAudio() {
  if (!audio) audio = new AudioContext();
  return audio.resume();
}
beepInput.addEventListener("change", () => {
  if (beepInput.checked) startAudio();
  else if (audio) for (const beep of beeps.values()) if (!beep.done) beep.osc.stop();
});
document.querySelector("#testBeep").addEventListener("click", async () => {
  await startAudio();
  scheduleBeep(audio.currentTime + 0.05);
});
// A square wave through a compressor: much louder than a sine at the same peak, without clipping.
function scheduleBeep(at) {
  const osc = audio.createOscillator(), gain = audio.createGain(), squash = audio.createDynamicsCompressor();
  const volume = Number(volumeInput.value);
  osc.type = "square";
  osc.frequency.value = 1500;
  gain.gain.setValueAtTime(0, at);
  gain.gain.linearRampToValueAtTime(volume, at + 0.005);
  gain.gain.setValueAtTime(volume, at + 0.3);
  gain.gain.linearRampToValueAtTime(0, at + 0.35);
  osc.connect(gain).connect(squash).connect(audio.destination);
  osc.start(at);
  osc.stop(at + 0.36);
  return osc;
}
function updateBeeps(picks, inSeconds) {
  if (!beepInput.checked || !audio || audio.state !== "running") return;
  const now = audio.currentTime, seen = new Set();
  for (const pick of picks) {
    seen.add(pick.id);
    const at = now + Math.max(0, inSeconds(pick));
    const old = beeps.get(pick.id);
    if (old && (old.done || old.at <= now)) { old.done = true; continue; }
    if (old && Math.abs(old.at - at) < 0.02) continue;
    if (old) old.osc.stop();
    beeps.set(pick.id, {osc: scheduleBeep(at), at, done: false});
  }
  for (const [id, beep] of beeps) {
    if (seen.has(id)) continue;
    // Gone from the plan: it has crossed (let a beep that is due play) or the track was lost.
    if (!beep.done && beep.at > now + 0.3) { beep.osc.stop(); beeps.delete(id); continue; }
    beep.done = true;
    if (beep.at < now - 10) beeps.delete(id);
  }
}
async function tick() {
  try {
    const asked = performance.now();
    const data = await (await fetch("/stats")).json();
    // Server time now: its stamp plus about half the round trip.
    const serverNow = (data.time || Date.now() / 1000) + (performance.now() - asked) / 2000;
    const inSeconds = (pick) => pick.t_pick - serverNow;
    const coming = (data.picks || []).filter((p) => inSeconds(p) > 0);   // /pick also lists crossed ones
    updateBeeps(coming, inSeconds);
    if (!synced && typeof data.confidence === "number") {
      conf.value = data.confidence;
      confLabel.textContent = Number(data.confidence).toFixed(2);
      speedInput.value = data.manual_speed == null ? "" : data.manual_speed;
      pickDistInput.value = data.pick_distance_mm;
      gridInput.checked = !!data.grid;
      synced = true;
    }
    document.querySelector("#state").textContent = data.message;
    document.querySelector("#title").textContent = data.title || "Live";
    document.querySelector("#note").textContent = data.note || "";
    document.querySelector("#model").textContent = data.model_id || "";
    if (data.frame && data.canvas) layout = {frame: data.frame, canvas: data.canvas};
    const c = data.crop;
    document.querySelector("#cropLabel").textContent = c
      ? `x ${c[0]}–${c[2]}, y ${c[1]}–${c[3]} (${c[2] - c[0]}×${c[3] - c[1]} of ${data.frame ? data.frame.join("×") : "?"})`
      : "full frame";
    const speed = data.belt_speed_mm_s == null ? "belt speed learning" : `belt ${Math.round(data.belt_speed_mm_s)} mm/s`;
    document.querySelector("#speedLabel").textContent = data.speed_source === "measured"
      ? `using measured ${Math.round(data.belt_speed_mm_s)} mm/s from the moving objects`
      : data.speed_source === "entered" ? "using entered speed until an object is measured" : "no speed: waiting for a moving object";
    const cal = data.calibration;
    document.querySelector("#calLabel").textContent = !cal ? "placeholder (millimetres are not real yet)"
      : cal.pixel_pts.length > 4 ? `from checkerboard (${cal.pixel_pts.length} corners)` : "from four clicked corners";
    document.querySelector("#lensLabel").textContent = data.lens
      ? `corrected (${data.lens.views} views, ${data.lens.rms.toFixed(2)} px)` : "not corrected";
    document.querySelector("#viewsLabel").textContent = `${data.lens_views} views (need 8+)`;
    if (!pickingZero) zeroLabel.textContent = data.pick_zero_px
      ? `zero at pixel ${data.pick_zero_px.map(Math.round).join(", ")} · pick line x ${data.pick_line_mm} mm`
      : `no zero point: measured from the downstream edge of the view · pick line x ${data.pick_line_mm} mm`;
    const next = coming[0];
    const more = coming.length - 1;
    document.querySelector("#pick").textContent = next
      ? `Next pick in ${inSeconds(next).toFixed(2)} s · y ${next.y_mm.toFixed(0)} mm across` +
        (next.angle_deg == null ? "" : ` · rotation ${next.angle_deg.toFixed(0)}°`) + ` · pick line x ${data.pick_line_mm} mm` +
        (more > 0 ? ` · ${more} more coming` : "")
      : (data.previews || []).length
        ? "Not moving: " + data.previews.map((p) => `y ${p.y_mm.toFixed(0)} mm` + (p.angle_deg == null ? "" : `, rotation ${p.angle_deg.toFixed(0)}°`)
            + (p.in_s == null ? "" : ` (${p.in_s.toFixed(1)} s at belt speed)`)).join(" · ")
        : "No pick planned";
    document.querySelector("#stats").textContent = data.ready
      ? `${data.detections} detections · ${data.tracks || 0} tracked · ${speed} · ${data.infer_ms} ms · ${data.fps} fps · ${data.source}` +
        (data.camera ? ` ${data.camera.join("×")}, detector on full resolution` : "")
      : data.source || "";
  } catch (err) {
    document.querySelector("#state").textContent = "Reconnecting…";
  }
}
setInterval(tick, 500);
tick();
</script>
</body>
</html>
"""


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt: str, *args) -> None:
        return

    def do_GET(self) -> None:
        path = self.path.split("?", 1)[0]
        if path == "/":
            body = PAGE.encode()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        if path == "/stats":
            with _lock:
                # The server clock, so the page can count down to t_pick without trusting its own clock.
                body = json.dumps(dict(_status, time=time.time())).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        if path in ("/frame.jpg", "/raw.jpg"):
            # The camera frame without overlays: undistorted, or raw as the sensor gives it.
            with _lock:
                frame = _clean_frame if path == "/frame.jpg" else _raw_frame
            if frame is None:
                self.send_error(503)
                return
            body = encode(frame)
            self.send_response(200)
            self.send_header("Content-Type", "image/jpeg")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        if path == "/checkerboard.pdf":
            body = calibration.printable_board()
            self.send_response(200)
            self.send_header("Content-Type", "application/pdf")
            self.send_header("Content-Disposition", 'inline; filename="checkerboard-a5.pdf"')
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        if path == "/pick":
            now = time.time()
            with _lock:
                payload = {
                    "time": now,
                    "speed_mm_s": _status["belt_speed_mm_s"],
                    "speed_source": _status["speed_source"],
                    "pick_line_mm": _status["pick_line_mm"],
                    "pick_distance_mm": _status["pick_distance_mm"],
                    "camera_cal_id": None,
                    "picks": [dict(pick, in_s=round(pick["t_pick"] - now, 3)) for pick in _status["picks"]],
                }
            payload["camera_cal_id"] = camera_cal_id()
            body = json.dumps(payload).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        if path in ("/point", "/record", "/robot_pose", "/sort_record"):
            if path == "/record":
                body = json.dumps(record_payload()).encode()
            elif path == "/sort_record":
                body = json.dumps(_sort_rec.status()).encode()
            elif path == "/robot_pose":
                with _lock:
                    pose = dict(_robot_pose) if _robot_pose is not None else None
                    w, h = (_status.get("frame") or [VIEW_WIDTH, 400])[:2]
                payload = dict(pose, geometry=robot_pose_geometry(pose, int(w), int(h))) if pose else {"active": False}
                body = json.dumps(payload).encode()
            else:
                with _lock:
                    body = json.dumps(_status["point"]).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        if path == "/snapshot":
            with _lock:
                frame = _clean_frame
            if frame is None:
                self.send_error(503, "no camera frame yet")
                return
            body = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 90])[1].tobytes()
            self.send_response(200)
            self.send_header("Content-Type", "image/jpeg")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        if path == "/frame":
            global _last_full_req, _last_clean_req
            clean_view_wanted = "view=clean" in self.path
            now_req = time.monotonic()
            with _frame_cond:
                if clean_view_wanted:
                    _last_clean_req = now_req
                else:
                    _last_full_req = now_req
                frame = (_jpeg_clean or _jpeg) if clean_view_wanted else _jpeg
            if frame is None:
                self.send_error(503)
                return
            self.send_response(200)
            self.send_header("Content-Type", "image/jpeg")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(frame)))
            self.end_headers()
            self.wfile.write(frame)
            return
        if path == "/stream":
            global _full_viewers, _clean_viewers
            clean_view_wanted = "view=clean" in self.path
            self.send_response(200)
            self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            last_seq = -1
            with _frame_cond:
                if clean_view_wanted:
                    _clean_viewers += 1
                else:
                    _full_viewers += 1
            try:
                while True:
                    with _frame_cond:
                        _frame_cond.wait_for(
                            lambda: _frame_seq != last_seq and ((_jpeg_clean or _jpeg) if clean_view_wanted else _jpeg) is not None,
                            timeout=1.0,
                        )
                        if _frame_seq == last_seq:
                            continue
                        last_seq = _frame_seq
                        frame = (_jpeg_clean or _jpeg) if clean_view_wanted else _jpeg
                    if frame is None:
                        continue
                    chunk = b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + frame + b"\r\n"
                    self.wfile.write(chunk)
                    self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError):
                return
            finally:
                with _frame_cond:
                    if clean_view_wanted:
                        _clean_viewers = max(0, _clean_viewers - 1)
                    else:
                        _full_viewers = max(0, _full_viewers - 1)
        self.send_error(404)

    def do_POST(self) -> None:
        path = self.path.split("?", 1)[0]
        if path in ("/sort_record/start", "/sort_record/stop", "/sort_record/event"):
            length = int(self.headers.get("Content-Length", "0"))
            try:
                data = json.loads(self.rfile.read(length) or b"{}") if length else {}
                if path == "/sort_record/start":
                    with _lock:
                        meta = {
                            "model_id": _status.get("model_id"),
                            "confidence": _status.get("confidence"),
                            "crop": _status.get("crop"),
                            "calibration": _status.get("calibration"),
                            "pick_line_mm": _status.get("pick_line_mm"),
                            **(data or {}),
                        }
                    meta["camera_cal_id"] = camera_cal_id()
                    cal = _load_robot_cal()
                    if cal is not None:
                        meta["robot_cal"] = cal.to_dict()
                    result = _sort_rec.start(meta)
                elif path == "/sort_record/event":
                    result = {"ok": _sort_rec.add_event(data)}
                else:
                    result = _sort_rec.stop()
            except (ValueError, TypeError, OSError) as exc:
                result = {"ok": False, "error": str(exc)}
            body = json.dumps(result).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        if path in ("/record/start", "/record/stop"):
            length = int(self.headers.get("Content-Length", "0"))
            try:
                data = json.loads(self.rfile.read(length) or b"{}") if length else {}
                result = start_recording(data) if path == "/record/start" else record_payload(_frames.stop())
            except (ValueError, TypeError, OSError) as exc:
                result = record_payload(dict(_frames.status(), message=f"Record error: {exc}"))
            body = json.dumps(result).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        if path not in ("/settings", "/calibrate", "/point", "/robot_pose"):
            self.send_error(404)
            return
        length = int(self.headers.get("Content-Length", "0"))
        raw = self.rfile.read(length) if length else b"{}"
        status = 200
        try:
            if path == "/settings":
                apply_settings(json.loads(raw))
                message = "ok"
            elif path == "/point":
                message = measure_point(json.loads(raw)["px"])
            elif path == "/robot_pose":
                message = set_robot_pose(json.loads(raw))
            else:
                message = calibrate(json.loads(raw))
        except (ValueError, TypeError, AttributeError, KeyError, cv2.error) as exc:
            if path in ("/settings", "/point"):
                self.send_error(400, str(exc))
                return
            status, message = 400, str(exc)
        body = json.dumps({"ok": status == 200, "message": message}).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


def main() -> None:
    load_env()
    parser = argparse.ArgumentParser(description="Live local detector")
    parser.add_argument("--source", default="0", help="Webcam index, video file, or RTSP URL")
    parser.add_argument("--host", default=HOST, help="Use 0.0.0.0 to serve the page on the local network")
    parser.add_argument("--port", type=int, default=PORT)
    parser.add_argument("--detector", choices=("cutlery", "rfdetr", "seg"), default="cutlery",
                        help="seg: RF-DETR Seg Nano trained on the Orbbec belt (outlines from its own masks, no SAM)")
    parser.add_argument("--no-sam", action="store_true", help="rfdetr: boxes only, no SAM2 outlines (no angle for the robot)")
    parser.add_argument("--model", default=None,
                        help="a model folder in models/ (detector_models.py), or 'selected' for the one chosen on the "
                             "touchscreen (selected_model.txt); overrides --detector")
    parser.add_argument("--exit-on-camera-loss", action="store_true",
                        help="exit (code 3) when the camera can't be opened or stops, for live_watch.sh to restart it")
    parser.add_argument("--camera-size", default=f"{CAMERA_SIZE[0]}x{CAMERA_SIZE[1]}",
                        help="Webcam resolution, WIDTHxHEIGHT (the lens and belt calibration are for this size's view), or 'default'")
    parser.add_argument("--rotate", type=int, choices=(0, 180), default=None,
                        help=f"turn frames 180 degrees; default {CAMERA_ROTATE} for a webcam, 0 for a video file")
    parser.add_argument("--record", action="store_true",
                        help="save every frame with a detection and its grips to grip_runs/live_<time>/ for pick_review.py")
    parser.add_argument("--max-fps", type=float, default=0.0,
                        help="cap detector loop frame rate to leave GPU/CPU headroom for the touchscreen (0 = uncapped)")
    parser.add_argument("--stream-width", type=int, default=0,
                        help="downscale /stream?view=clean MJPEG output to this width in px (0 = keep view width 640)")
    args = parser.parse_args()
    camera_size = None if args.camera_size == "default" else tuple(int(v) for v in args.camera_size.lower().split("x"))
    rotate = args.rotate if args.rotate is not None else (CAMERA_ROTATE if args.source.isdigit() else 0)   # the Orbbec: 0
    load_settings()
    global _exit_on_camera_loss, _stream_width
    _exit_on_camera_loss = args.exit_on_camera_loss
    _stream_width = max(0, int(args.stream_width))
    if args.model:
        import detector_models
        name = detector_models.selected() if args.model == "selected" else args.model
        publish(placeholder(f"Loading {name}…"), ready=False, message=f"Loading {name}", source=args.source, title=name)
        try:
            model = detector_models.read(detector_models.MODELS_DIR / name)
            with _lock:
                _status["confidence"] = model["confidence"]
            predict, model_id = load_model(model, sam=False if args.no_sam else None)
        except Exception as exc:
            publish(placeholder(f"Model {name} failed to load. See live.log."), ready=False, message=str(exc), source=args.source)
            print(f"model load failed: {exc}", flush=True)
            predict, model_id = None, ""
            model = {"classes": [], "seg": False, "confidence": 0}
        title = ", ".join(model["classes"]) or name
        note = (f"{model_id} from models/, {'outlines from its masks' if model['seg'] else 'boxes'}"
                f". Confidence starts at {model['confidence']}.")
    elif args.detector == "cutlery":
        with _lock:
            _status["confidence"] = 0.10
        publish(placeholder("Loading cutlery model…"), ready=False, message="Loading YOLOE-26l", source=args.source, title="Cutlery")
        try:
            predict, model_id = load_cutlery()
        except Exception as exc:
            publish(placeholder("Model failed to load. See the terminal."), ready=False, message=str(exc), source=args.source)
            print(f"model load failed: {exc}", flush=True)
            predict, model_id = None, ""
        title = "Cutlery"
        note = "YOLOE-26l, prompted with fork, knife, spoon, and cutlery. Confidence starts at 0.10. Every moving object gets its own prediction; still objects get none. When one leaves the camera, its point continues across the black screen for 3 seconds. Move them along the belt arrow."
    elif args.detector == "seg":
        with _lock:
            _status["confidence"] = SEG_CONFIDENCE
        publish(placeholder("Loading RF-DETR Seg…"), ready=False, message="Loading RF-DETR Seg", source=args.source, title="Elongated metal object")
        try:
            predict, model_id = load_seg()
        except Exception as exc:
            publish(placeholder("Model failed to load. See the terminal."), ready=False, message=str(exc), source=args.source)
            print(f"model load failed: {exc}", flush=True)
            predict, model_id = None, ""
        title = "Elongated metal object"
        note = f"RF-DETR Seg Nano {model_id}, one class, outlines from its masks. Confidence starts at {SEG_CONFIDENCE}."
    else:
        with _lock:
            _status["confidence"] = 0.40
        publish(placeholder("Loading RF-DETR…"), ready=False, message="Loading RF-DETR", source=args.source, title="Elongated metal object")
        try:
            predict, model_id = load_rfdetr(sam=not args.no_sam)
        except Exception as exc:
            publish(placeholder("Model failed to load. See the terminal."), ready=False, message=str(exc), source=args.source)
            print(f"model load failed: {exc}", flush=True)
            predict, model_id = None, ""
        title = "Elongated metal object"
        note = (f"RF-DETR Small {model_id}, one class, " + ("boxes only." if args.no_sam else "outlined by SAM2.1-tiny.")
                + " Confidence starts at 0.40.")
    if predict is not None and model_id:
        recorder = None
        if args.record:
            import pick_record
            recorder = pick_record.Recorder()
        threading.Thread(target=run_video, args=(args.source, model_id, predict, title, note, camera_size, recorder, rotate == 180, max(0.0, float(args.max_fps))), daemon=True).start()
    server = ThreadingHTTPServer((args.host, args.port), Handler)
    print(f"http://{args.host}:{args.port}", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
