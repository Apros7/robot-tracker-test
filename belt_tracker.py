"""Track objects on a belt and predict where each one will be.

Pixels become belt millimetres through a homography from four markers. Every
moving object gets its own track and prediction; still objects get none. All
tracks share one speed along the belt, fitted over all of them. Position at a
future time is the track's last known position plus that speed times the
elapsed time.

The marker points below are placeholders. Replace PIXEL_PTS and BELT_MM with
measurements before the millimetres, or the pick line, mean anything physical.
"""

from __future__ import annotations

import itertools
import math
import os
import queue
import threading
from collections import deque

import cv2
import numpy as np

import grip
import gripper_spec

MODEL_ID = "easysort/elongated-metal-object-trial-6-rfdetr-small-t1"
VIDEO_SOURCE = 0
CAMERA_FPS = 30

# Pixel positions of flat markers, and where those markers sit on the belt in
# millimetres. x_mm points in the direction of travel. Placeholder for a 640x480
# camera with the belt moving down the image: belt +x is image +y.
PIXEL_PTS = np.array([[520, 40], [520, 440], [120, 440], [120, 40]], dtype=np.float32)
BELT_MM = np.array([[0, 0], [300, 0], [300, 300], [0, 300]], dtype=np.float32)
H, _ = cv2.findHomography(PIXEL_PTS, BELT_MM)

CAMERA_LATENCY_S = 0.0
# The pick line sits this far along the belt past the zero point (measured on the rig).
PICK_DISTANCE_MM = 427.0
# Zero point for the pick distance, in camera pixels; None = the most downstream point the camera sees.
PICK_ZERO_PX: tuple[float, float] | None = None
PICK_LINE_MM = 900.0  # replaced by configure_camera() once the frame size is known
MIN_SAMPLES = 3
MIN_SPEED_SAMPLES = 5     # require >=5 samples to override steady belt_speed (prevents +-25 mm/s 3-frame jitter!)
MATCH_GATE_MM = 55.0
LAST_SPEED_TTL_S = 180.0  # remember steady belt speed across empty-belt gaps for candidate matching
FORGET_AFTER_S = 3.0
# A coasting prediction outlives FORGET_AFTER_S until it is this far past the pick line, and
# stays in snapshot()'s plan (so in /pick, with t_pick in the past) until then: the robot can
# still catch it downstream of the line. The reach ends about 280 mm past the pick line on the rig.
PAST_PICK_MM = 350.0
MAX_COAST_S = 30.0
# A detection becomes a track (a prediction) once it moves at least MOVE_MM_S over the
# last MOVE_WINDOW_S; a seen track slower than STILL_MM_S over that window loses it again.
MOVE_MM_S = 60.0
STILL_MM_S = 40.0
# 1.0 s holds 3 samples at the ~4.5 fps of RF-DETR + SAM2; 0.5 s did not (AGENTS.md).
MOVE_WINDOW_S = 1.0
# A detection that isn't (yet) moving is forgotten after this long unseen.
CANDIDATE_FORGET_S = 1.0
# Every sighting stays in the fit, so a long look keeps tightening the estimate.
MAX_SAMPLES = 20000

# Tracks of moving objects: id -> samples (t, x_mm, y_mm). Only these are predicted.
history: dict[int, deque] = {}
# Detections not moving (yet), each with its samples of the last MOVE_WINDOW_S.
_candidates: list[deque] = []
_next_id = itertools.count(1)
# Moving objects found since reset (one per promotion to a track), for the touchscreen's "objects
# detected". An object that stops and moves again is promoted again, so it counts twice.
promoted_total = 0
belt_speed: float | None = None
# Remembered steady belt speed (speed_mm_s, t) across empty-belt gaps so the next object
# entering on a fast belt matches Frame 1 -> Frame 2 immediately instead of assuming vx = 0.
_last_speed: tuple[float, float] | None = None
# Entered belt speed. Used only until the moving object gives a measured one.
manual_speed: float | None = None
_frame_size: tuple[int, int] | None = None
# Recent long-axis angles of each track's object, for a steady pickup rotation.
_angles: dict[int, deque] = {}
_sizes: dict[int, tuple[float, float]] = {}  # last measured (length, width) in mm
_areas: dict[int, float] = {}                # last measured polygon area in mm^2
lock = threading.Lock()
# Below this length/width ratio an outline has no clear long axis.
MIN_ELONGATION = 1.5
# Ignore tiny wires/fragments where both dimensions are under 40 x 20 mm (4 cm x 2 cm).
MIN_OBJ_LENGTH_MM = 40.0
MIN_OBJ_WIDTH_MM = 20.0


def is_too_small(size_mm) -> bool:
    if not size_mm or len(size_mm) < 2:
        return False
    a, b = float(size_mm[0]), float(size_mm[1])
    return max(a, b) < MIN_OBJ_LENGTH_MM and min(a, b) < MIN_OBJ_WIDTH_MM
# Grip points (grip.choose, ~110 ms per outline) run in their own thread, once per track and again at
# most every GRIP_REFRESH_S while it is seen. Per track: "grip" (the last grip found, as an offset
# from the outline's centre: dx_mm, dy_mm, plus angle_deg, width_mm, thin), "tries" (outlines checked),
# "busy" (queued), "t" (when last queued). An outline that fails keeps the last grip found.
GRIP_REFRESH_S = 0.7
GRIP_GIVE_UP = 2          # this many outlines checked without any grip -> grip_status "none"
_grips: dict[int, dict] = {}
# Detection confidences of each track's object (all its sightings), for the mean in /pick ("conf").
_confs: dict[int, list] = {}
_grip_jobs: queue.Queue = queue.Queue()


def reset() -> None:
    """Clear tracks and the speed estimate. Used by tests and each live run."""
    global belt_speed, _last_speed, _next_id, promoted_total
    with lock:
        history.clear()
        _candidates.clear()
        _angles.clear()
        _sizes.clear()
        _areas.clear()
        _grips.clear()
        _confs.clear()
        belt_speed = None
        _last_speed = None
        _next_id = itertools.count(1)
        promoted_total = 0


def set_calibration(pixel_pts, belt_mm) -> None:
    """Replace the marker points (four or more). Tracks in the old millimetres are dropped."""
    global H, PIXEL_PTS, BELT_MM
    pixel_pts = np.asarray(pixel_pts, dtype=np.float32).reshape(-1, 2)
    belt_mm = np.asarray(belt_mm, dtype=np.float32).reshape(-1, 2)
    if len(pixel_pts) < 4 or len(pixel_pts) != len(belt_mm):
        raise ValueError("need at least four matching points")
    homography, _ = cv2.findHomography(pixel_pts, belt_mm)
    if homography is None:
        raise ValueError("Those points do not give a usable mapping")
    PIXEL_PTS, BELT_MM, H = pixel_pts, belt_mm, homography
    reset()
    if _frame_size is not None:
        configure_camera(*_frame_size)


def set_pick_distance(mm: float) -> None:
    """Move the pick line to `mm` past the zero point."""
    global PICK_DISTANCE_MM
    PICK_DISTANCE_MM = float(mm)
    if _frame_size is not None:
        configure_camera(*_frame_size)


def set_pick_zero(pixel: tuple[float, float] | None) -> None:
    """Measure the pick distance from this camera pixel, or from the edge of view when None."""
    global PICK_ZERO_PX
    PICK_ZERO_PX = None if pixel is None else (float(pixel[0]), float(pixel[1]))
    if _frame_size is not None:
        configure_camera(*_frame_size)


def pick_zero_mm() -> float:
    """Belt x of the zero point the pick distance is measured from."""
    if PICK_ZERO_PX is not None:
        return float(to_belt_mm([PICK_ZERO_PX])[0][0])
    return float(camera_corners_mm()[:, 0].max())


def configure_camera(width: int, height: int) -> None:
    """Put the pick line PICK_DISTANCE_MM past the zero point."""
    global PICK_LINE_MM, _frame_size
    _frame_size = (width, height)
    PICK_LINE_MM = pick_zero_mm() + PICK_DISTANCE_MM


def camera_corners_mm() -> np.ndarray:
    width, height = _frame_size or (640, 480)
    return to_belt_mm([[0, 0], [width, 0], [width, height], [0, height]])


def pick_line_pixels(x_mm: float | None = None) -> np.ndarray:
    """Two pixel points on the line across the belt at `x_mm` (default the pick line), spanning the width the camera sees."""
    x_mm = PICK_LINE_MM if x_mm is None else x_mm
    y_values = camera_corners_mm()[:, 1]
    return to_pixels([[x_mm, float(y_values.min())], [x_mm, float(y_values.max())]])


def _speed() -> float | None:
    return belt_speed if belt_speed is not None else manual_speed


def speed_source() -> str | None:
    if belt_speed is not None:
        return "measured"
    return "entered" if manual_speed is not None else None


def to_belt_mm(points_px: np.ndarray) -> np.ndarray:
    pts = np.asarray(points_px, dtype=np.float32).reshape(-1, 1, 2)
    if len(pts) == 0:
        return np.zeros((0, 2), np.float32)
    return cv2.perspectiveTransform(pts, H).reshape(-1, 2)


def to_pixels(points_mm: np.ndarray) -> np.ndarray:
    pts = np.asarray(points_mm, dtype=np.float32).reshape(-1, 1, 2)
    if len(pts) == 0:
        return np.zeros((0, 2), np.float32)
    return cv2.perspectiveTransform(pts, np.linalg.inv(H)).reshape(-1, 2)


def travel_direction() -> np.ndarray:
    """Unit vector in image pixels for belt +x (the direction of travel)."""
    direction = to_pixels([[200.0, 200.0]])[0] - to_pixels([[0.0, 200.0]])[0]
    length = float(np.hypot(*direction))
    return direction / length if length >= 1 else np.array([1.0, 0.0], np.float32)


def detection_centres(predictions):
    """Pixel centres from an Inference result (dict or response object)."""
    preds = predictions.get("predictions", []) if isinstance(predictions, dict) else getattr(predictions, "predictions", [])
    out = []
    for pred in preds:
        x = pred["x"] if isinstance(pred, dict) else pred.x
        y = pred["y"] if isinstance(pred, dict) else pred.y
        out.append((x, y))
    return np.array(out, dtype=np.float32).reshape(-1, 2)


def track_slope(samples):
    """Least-squares velocity (mm/s) along the belt for one track."""
    times = np.array([sample[0] for sample in samples])
    positions = np.array([sample[1] for sample in samples])
    if len(times) < MIN_SAMPLES or times[-1] - times[0] < 0.1:
        return None
    velocity, _ = np.polyfit(times - times[0], positions, 1)
    return float(velocity)


def shared_slope(tracks) -> float | None:
    """Belt speed (mm/s along x) fitted over all tracks at once: one slope, an offset per track.

    Tracks with fewer than MIN_SAMPLES samples or under 0.1 s are left out; None if none is left.
    Trims single-frame partial-mask outliers (> 20 mm off a track's median pairwise slope) so one
    glitchy mask cannot drag a steady belt speed off by 25%+.
    """
    num = den = 0.0
    min_n = MIN_SPEED_SAMPLES if _last_speed is not None else MIN_SAMPLES
    for samples in tracks:
        if len(samples) < min_n or samples[-1][0] - samples[0][0] < 0.1:
            continue
        arr = np.array(samples, np.float64)
        ts, xs = arr[:, 0], arr[:, 1]
        if len(arr) >= 5:
            # Drop genuine single-frame partial-mask jumps (> 25 mm off OLS line) without touching normal noise
            dt0 = ts - ts.mean()
            den0 = float(dt0 @ dt0)
            if den0 > 0:
                v0 = float(dt0 @ (xs - xs.mean())) / den0
                resid = np.abs((xs - xs.mean()) - v0 * dt0)
                mad = 1.4826 * float(np.median(resid))
                keep = resid <= max(25.0, 4.0 * mad)
                if keep.sum() >= 3 and (ts[keep][-1] - ts[keep][0]) >= 0.1:
                    ts, xs = ts[keep], xs[keep]
        dt = ts - ts.mean()
        num += float(dt @ (xs - xs.mean()))
        den += float(dt @ dt)
    return num / den if den > 0 else None


def _recent(samples, t_now: float) -> list:
    """The samples of the last MOVE_WINDOW_S before t_now, oldest first."""
    out = []
    for sample in reversed(samples):
        if sample[0] < t_now - MOVE_WINDOW_S:
            break
        out.append(sample)
    return out[::-1]


def _velocity(samples) -> tuple[float, float] | None:
    """(vx, vy) in belt mm/s over the last MOVE_WINDOW_S of samples; None with under 3 samples or 0.1 s."""
    recent = _recent(samples, samples[-1][0])
    if len(recent) < 3 or recent[-1][0] - recent[0][0] < 0.1:
        return None
    arr = np.array(recent, np.float64)
    t = arr[:, 0] - arr[0, 0]
    return float(np.polyfit(t, arr[:, 1], 1)[0]), float(np.polyfit(t, arr[:, 2], 1)[0])


def _hint_speed(t: float) -> float | None:
    """Best known belt speed (mm/s) for fast candidate matching & Frame-2 promotion: live speed,
    manual speed, or the recently remembered steady belt speed across empty-belt gaps."""
    s = _speed()
    if s is not None:
        return s
    if _last_speed is not None and _last_speed[0] >= MOVE_MM_S and 0.0 <= (t - _last_speed[1]) <= LAST_SPEED_TTL_S:
        return _last_speed[0]
    return None


def _predicted(samples, t: float, tracked: bool) -> tuple[float, float, float]:
    """Where a track or candidate should be at t (belt mm), and how far off a detection may be."""
    t_last, x_last, y_last = samples[-1]
    dt = max(0.0, t - t_last)
    if tracked:
        velocity = _speed()
        if velocity is None:
            if len(samples) >= 2 and (samples[-1][0] - samples[0][0]) >= 0.08:
                velocity = (samples[-1][1] - samples[0][1]) / (samples[-1][0] - samples[0][0])
            else:
                velocity = (_velocity(samples) or (0.0, 0.0))[0]
        gate = max(MATCH_GATE_MM, 0.25 * abs(velocity) * dt) if belt_speed else max(3 * MATCH_GATE_MM, 0.5 * abs(velocity) * dt)
        return x_last + velocity * dt, y_last, gate
    vel = _velocity(samples)
    if vel is not None:
        return x_last + vel[0] * dt, y_last + vel[1] * dt, 3 * MATCH_GATE_MM
    if len(samples) >= 2 and (samples[-1][0] - samples[0][0]) >= 0.08:
        dt2 = samples[-1][0] - samples[0][0]
        vx = (samples[-1][1] - samples[0][1]) / dt2
        vy = (samples[-1][2] - samples[0][2]) / dt2
        return x_last + vx * dt, y_last + vy * dt, 3 * MATCH_GATE_MM
    return x_last, y_last, 3 * MATCH_GATE_MM


def _pair_promotes(samples, hint: float | None) -> bool:
    """Fast 2-sample promotion when a steady belt speed is already known: confirms the object
    moved downstream in step with the belt so grip calculation starts on Frame 2."""
    if hint is None or hint <= 0 or len(samples) != 2:
        return False
    dt = samples[1][0] - samples[0][0]
    if dt < 0.08:
        return False
    vx = (samples[1][1] - samples[0][1]) / dt
    vy = (samples[1][2] - samples[0][2]) / dt
    return max(MOVE_MM_S, 0.45 * hint) <= vx <= 1.65 * hint and abs(vy) <= max(60.0, 0.35 * hint)


def _match(t, points_mm) -> set[int]:
    """Give each detection to the nearest predicted track or candidate, nearest pairs first.

    Unmatched detections become candidates. A candidate that moves becomes a track,
    a seen track that stops goes back to being a candidate. Returns the indices of
    the detections that belong to a track after this frame.
    """
    global promoted_total
    points_mm = np.asarray(points_mm, dtype=np.float32).reshape(-1, 2)
    hint = _hint_speed(t)
    owners = [(track_id, samples) for track_id, samples in history.items()]
    owners += [(None, samples) for samples in _candidates]
    pairs = []
    for k, (track_id, samples) in enumerate(owners):
        x_pred, y_pred, gate = _predicted(samples, t, track_id is not None)
        # For a 1-sample candidate when belt speed is known, also test moving-with-belt prediction
        # so fast-belt objects (300-500 mm/s) match Frame 1 -> Frame 2 cleanly even across a drop.
        cand_move_pred = None
        if track_id is None and len(samples) == 1 and hint is not None and hint > 0:
            t_last, x_last, y_last = samples[-1]
            dt = max(0.0, t - t_last)
            if dt > 0.0:
                move_gate = max(2.0 * MATCH_GATE_MM, 0.45 * hint * dt)
                cand_move_pred = (x_last + hint * dt, y_last, move_gate)
        for j, (x_mm, y_mm) in enumerate(points_mm):
            best_d = None
            distance = float(np.hypot(x_mm - x_pred, y_mm - y_pred))
            if distance < gate:
                best_d = distance
            if cand_move_pred is not None:
                md = float(np.hypot(x_mm - cand_move_pred[0], y_mm - cand_move_pred[1]))
                if md < cand_move_pred[2] and (best_d is None or md < best_d):
                    best_d = md
            if best_d is not None:
                pairs.append((best_d, k, j))
    taken_owner, taken_point = {}, {}
    for _, k, j in sorted(pairs):
        if k not in taken_owner and j not in taken_point:
            taken_owner[k], taken_point[j] = j, k
    for k, j in taken_owner.items():
        owners[k][1].append((t, float(points_mm[j][0]), float(points_mm[j][1])))

    kept: list[deque] = []
    tracked_points = set()
    for k, (track_id, samples) in enumerate(owners):
        seen = k in taken_owner
        if track_id is not None:
            velocity = _velocity(samples) if seen else None
            if velocity is not None and np.hypot(*velocity) < STILL_MM_S:
                del history[track_id]
                kept.append(deque(_recent(samples, t)))
            elif seen:
                tracked_points.add(taken_owner[k])
            continue
        while samples and samples[0][0] < t - MOVE_WINDOW_S:
            samples.popleft()
        if not samples or t - samples[-1][0] > CANDIDATE_FORGET_S:
            continue
        velocity = _velocity(samples)
        if seen and ((velocity is not None and velocity[0] >= MOVE_MM_S) or _pair_promotes(samples, hint)):
            history[next(_next_id)] = deque(samples, maxlen=MAX_SAMPLES)
            promoted_total += 1
            tracked_points.add(taken_owner[k])
        else:
            kept.append(samples)
    kept += [deque([(t, float(x), float(y))]) for j, (x, y) in enumerate(points_mm) if j not in taken_point]
    _candidates[:] = kept
    return tracked_points


def update(t, centres_px) -> set[int]:
    """Feed one frame: timestamp (s) and detection centres in pixels.

    Returns the indices of the detections that belong to a track (a moving object).
    """
    global belt_speed, _last_speed
    centres_px = np.asarray(centres_px, dtype=np.float32).reshape(-1, 2)
    with lock:
        tracked = _match(t, to_belt_mm(centres_px))
        slope = shared_slope(history.values())
        if slope is not None and slope >= MOVE_MM_S:
            belt_speed = slope
            _last_speed = (slope, t)
        elif belt_speed is None and history and _last_speed is not None and _last_speed[0] >= MOVE_MM_S and 0.0 <= (t - _last_speed[1]) <= LAST_SPEED_TTL_S:
            belt_speed = _last_speed[0]
        for track_id in [key for key in history if _expired(key, t)]:
            del history[track_id]
        if not history:
            belt_speed = None
    return tracked


def _expired(track_id, t) -> bool:
    """Unseen for FORGET_AFTER_S, and no longer heading for the pick line."""
    samples = history[track_id]
    unseen = t - samples[-1][0]
    if unseen <= FORGET_AFTER_S:
        return False
    speed = _speed()
    if unseen > MAX_COAST_S or not speed or speed <= 0 or len(samples) < MIN_SAMPLES:
        return True
    t_ref, x_ref, _ = _reference(track_id)
    return x_ref + speed * (t - t_ref) > PICK_LINE_MM + PAST_PICK_MM


def _reference(track_id):
    """Noise-reduced (t_ref, x_ref, y) for a track using the shared belt speed."""
    speed = _speed()
    samples = history[track_id]
    times = np.array([sample[0] for sample in samples])
    positions = np.array([sample[1] for sample in samples])
    sideways = np.array([sample[2] for sample in samples])
    t_ref = float(times[-1])
    x_ref = float(np.mean(positions + speed * (t_ref - times)))
    return t_ref, x_ref, float(np.median(sideways))


def predict_position(track_id, t_query):
    """Belt position (x_mm, y_mm) of object `track_id` at absolute time `t_query`."""
    with lock:
        speed = _speed()
        if speed is None or len(history.get(track_id, ())) < MIN_SAMPLES:
            return None
        t_ref, x_ref, y_mm = _reference(track_id)
        return x_ref + speed * (t_query - t_ref), y_mm


def pick_plan():
    """For every trusted object upstream of the pick line: when it arrives and where (y)."""
    plan = {}
    with lock:
        speed = _speed()
        if not speed or speed <= 0:
            return plan
        for track_id, samples in history.items():
            if len(samples) < MIN_SAMPLES:
                continue
            t_ref, x_ref, y_mm = _reference(track_id)
            if x_ref < PICK_LINE_MM:
                plan[track_id] = {"t_pick": t_ref + (PICK_LINE_MM - x_ref) / speed, "y_mm": y_mm}
    return plan


def snapshot(t_now: float) -> dict:
    """Tracks, shared speed, and where each trusted object will be.

    The plan has every trusted object up to PAST_PICK_MM past the pick line; t_pick is in the
    past for the ones that have crossed it.
    """
    with lock:
        speed = _speed()
        source = speed_source()
        tracks = []
        for track_id, samples in history.items():
            t_last, x_last, y_last = samples[-1]
            trusted = speed is not None and len(samples) >= MIN_SAMPLES
            points = []
            if trusted:
                t_ref, x_ref, y_mm = _reference(track_id)
                points.append({
                    "t": t_now,
                    "dt": 0.0,
                    "x_mm": x_ref + speed * (t_now - t_ref),
                    "y_mm": y_mm,
                })
            tracks.append({
                "id": track_id,
                "t": t_last,
                "seen": abs(t_last - t_now) < 1e-6,
                "age": t_now - t_last,
                "seen_for": t_last - samples[0][0],
                "x_mm": x_last,
                "y_mm": y_last,
                "trusted": trusted,
                "points": points,
            })
        plan = {}
        if speed and speed > 0:
            for track in tracks:
                if not track["trusted"]:
                    continue
                current = track["points"][0]
                if current["x_mm"] < PICK_LINE_MM + PAST_PICK_MM:
                    plan[track["id"]] = {
                        "t_pick": t_now + (PICK_LINE_MM - current["x_mm"]) / speed,
                        "y_mm": current["y_mm"],
                    }
        return {"speed": speed, "source": source, "tracks": tracks, "plan": plan}


def _inside(point, shape) -> bool:
    height, width = shape[:2]
    x_px, y_px = point
    return -30 <= x_px < width + 30 and -30 <= y_px < height + 30


def annotate(image: np.ndarray, t: float, preds: list, grid: bool = False,
             height_map: np.ndarray | None = None) -> dict:
    """Update the tracker from this frame and draw every track's predicted position.

    A detection with an outline ("polygon", in pixels) is located by the outline's
    centre and gets a pickup rotation; otherwise the box centre is used.
    When `height_map` (view-size float32 mm above belt, nan = invalid) is given,
    grip.choose avoids landing open fingers on neighbouring stones.
    """
    ordered = sorted(preds, key=lambda pred: pred.get("confidence", 0), reverse=True)
    poses = [object_pose(pred["polygon"]) if pred.get("polygon") is not None else None for pred in ordered]
    centres = np.array(
        [to_pixels([[pose["x_mm"], pose["y_mm"]]])[0] if pose else [pred["x"], pred["y"]] for pred, pose in zip(ordered, poses)],
        np.float32,
    ).reshape(-1, 2)
    tracked = update(t, centres)
    info = snapshot(t)
    _remember_angles(info, poses, centres)
    _queue_grips(info, ordered, poses, centres, t, height_map=height_map)
    _apply_grips(info)
    if grid:
        _draw_grid(image)
    _draw_pick_line(image)
    _draw_belt_axis(image)
    info["previews"] = previews(centres, info["speed"], tracked, poses)
    for pose in poses:
        _draw_axis(image, pose)
    for preview in info["previews"]:
        _draw_preview(image, preview)
    names = _names_for_tracks(info["tracks"], ordered, centres)
    for track in info["tracks"]:
        _draw_grip(image, track)
    for track in info["tracks"]:
        plan = info["plan"].get(track["id"])
        coming = plan if plan and plan["t_pick"] >= t else None   # crossed ones get no countdown
        _draw_track(image, track, coming, names.get(track["id"]))
        _draw_pick_target(image, coming, t)
    speed = info["speed"]
    label = "belt speed: learning" if speed is None else f"belt {speed:.1f} mm/s ({info['source']})"
    cv2.putText(image, label, (16, 72), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 4, cv2.LINE_AA)
    cv2.putText(image, label, (16, 72), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (240, 240, 240), 1, cv2.LINE_AA)
    return info


def object_pose(polygon_px) -> dict | None:
    """Centre, long axis and size of an object outline, measured on the belt in millimetres.

    The outline is mapped to the belt first, so camera tilt does not skew the angle.
    `angle_deg` is the long axis measured from belt +x (travel) towards +y, in
    (-90, 90]. A parallel gripper closes across that axis, at the centre.
    """
    pts = to_belt_mm(np.asarray(polygon_px, np.float32).reshape(-1, 2)).astype(np.float64)
    if len(pts) < 3:
        return None
    origin = pts.mean(axis=0)
    x, y = (pts - origin).T
    xn, yn = np.roll(x, -1), np.roll(y, -1)
    cross = x * yn - xn * y
    area = cross.sum() / 2
    if abs(area) < 1.0:  # under 1 mm2
        return None
    cx = ((x + xn) * cross).sum() / (6 * area)
    cy = ((y + yn) * cross).sum() / (6 * area)
    sxx = ((x * x + x * xn + xn * xn) * cross).sum() / (12 * area) - cx * cx
    syy = ((y * y + y * yn + yn * yn) * cross).sum() / (12 * area) - cy * cy
    sxy = ((x * yn + 2 * x * y + 2 * xn * yn + xn * y) * cross).sum() / (24 * area) - cx * cy
    angle = 0.5 * np.arctan2(2 * sxy, sxx - syy)
    spread = np.sqrt(((sxx - syy) / 2) ** 2 + sxy ** 2)
    major, minor = (sxx + syy) / 2 + spread, (sxx + syy) / 2 - spread
    axis = np.array([np.cos(angle), np.sin(angle)])
    rel = pts - origin - [cx, cy]
    along, across = rel @ axis, rel @ np.array([-axis[1], axis[0]])
    degrees = float(np.degrees(angle))
    return {
        "x_mm": float(origin[0] + cx),
        "y_mm": float(origin[1] + cy),
        "angle_deg": degrees - 180 if degrees > 90 else degrees + 180 if degrees <= -90 else degrees,
        "length_mm": float(along.max() - along.min()),
        "width_mm": float(across.max() - across.min()),
        "area_mm2": float(abs(area)),
        "elongation": float(np.sqrt(major / max(minor, 1e-9))),
    }


def mean_angle(angles) -> float:
    """Average of axis angles, where +90 and -90 are the same direction."""
    doubled = np.radians(np.asarray(angles, np.float64) * 2)
    degrees = float(np.degrees(np.arctan2(np.sin(doubled).mean(), np.cos(doubled).mean())) / 2)
    return degrees + 180 if degrees <= -90 else degrees


def previews(centres_px: np.ndarray, speed: float | None, tracked=(), poses: list | None = None) -> list[dict]:
    """Where each detection would meet the pick line if it rode the belt from where it is now.

    For the still objects, which get no track. Detections whose index is in `tracked`
    (they belong to a track, which has its own pick) are left out.
    """
    out = []
    poses = poses or [None] * len(centres_px)
    for index, ((x_mm, y_mm), centre, pose) in enumerate(zip(to_belt_mm(centres_px), centres_px, poses)):
        if x_mm >= PICK_LINE_MM or index in tracked:
            continue
        out.append({
            "x_mm": float(x_mm),
            "y_mm": float(y_mm),
            "in_s": None if not speed or speed <= 0 else float((PICK_LINE_MM - x_mm) / speed),
            "from_px": (float(centre[0]), float(centre[1])),
            "pose": pose,
        })
    return out


PREVIEW_COLOR = (200, 120, 200)


AXIS_COLOR = (0, 230, 255)


def _mm_line(image: np.ndarray, a_mm, b_mm, color, thickness: int) -> None:
    a, b = (tuple(int(round(v)) for v in point) for point in to_pixels([a_mm, b_mm]))
    cv2.line(image, a, b, color, thickness, cv2.LINE_AA)


def _draw_axis(image: np.ndarray, pose: dict | None) -> None:
    """The measured long axis through the outline's centre, on the camera image."""
    if not pose:
        return
    centre = np.array([pose["x_mm"], pose["y_mm"]])
    axis = np.array([np.cos(np.radians(pose["angle_deg"])), np.sin(np.radians(pose["angle_deg"]))])
    if pose["elongation"] >= MIN_ELONGATION:
        _mm_line(image, centre - axis * pose["length_mm"] / 2, centre + axis * pose["length_mm"] / 2, AXIS_COLOR, 1)
    point = to_pixels([centre])[0]
    cv2.circle(image, (int(round(point[0])), int(round(point[1]))), 4, AXIS_COLOR, -1, cv2.LINE_AA)


def _draw_gripper(image: np.ndarray, x_mm: float, y_mm: float, angle_deg: float | None, size_mm, color) -> None:
    """The object's axis at the pickup point, with gripper fingers either side of it."""
    if angle_deg is None:
        return
    centre = np.array([x_mm, y_mm])
    axis = np.array([np.cos(np.radians(angle_deg)), np.sin(np.radians(angle_deg))])
    across = np.array([-axis[1], axis[0]])
    length, width = size_mm or (60.0, 15.0)
    _mm_line(image, centre - axis * length / 2, centre + axis * length / 2, color, 1)
    for side in (-1, 1):
        finger = centre + across * side * (width / 2 + 8)
        _mm_line(image, finger - axis * 12, finger + axis * 12, color, 3)


def _draw_preview(image: np.ndarray, preview: dict) -> None:
    point = to_pixels([[PICK_LINE_MM, preview["y_mm"]]])[0]
    target = (int(round(point[0])), int(round(point[1])))
    start = tuple(int(round(v)) for v in preview["from_px"])
    cv2.line(image, start, target, PREVIEW_COLOR, 1, cv2.LINE_AA)
    cv2.drawMarker(image, target, PREVIEW_COLOR, cv2.MARKER_DIAMOND, 14, 1, cv2.LINE_AA)
    pose = preview["pose"]
    label = f"y {preview['y_mm']:.0f} mm"
    if pose and pose["elongation"] >= MIN_ELONGATION:
        _draw_gripper(image, PICK_LINE_MM, preview["y_mm"], pose["angle_deg"], (pose["length_mm"], pose["width_mm"]), PREVIEW_COLOR)
        label += f"  {pose['angle_deg']:+.0f} deg"
    if preview["in_s"] is not None:
        label += f"  {preview['in_s']:.1f} s"
    _label(image, label, (target[0] + 10, target[1] - 10), PREVIEW_COLOR, 0.5)


def _nearest_detection(track: dict, centres: np.ndarray) -> int | None:
    """Index of the detection this frame that the seen track was matched to."""
    if not track["seen"] or len(centres) == 0:
        return None
    pixel = to_pixels([[track["x_mm"], track["y_mm"]]])[0]
    distances = np.linalg.norm(centres - pixel, axis=1)
    nearest = int(np.argmin(distances))
    return nearest if distances[nearest] < 20 else None


def _remember_angles(info: dict, poses: list, centres: np.ndarray) -> None:
    """Keep each track's recent angles, and put the averaged pickup rotation on its plan."""
    with lock:
        for store in (_angles, _sizes, _areas):
            for track_id in [key for key in store if key not in history]:
                del store[track_id]
    for track in info["tracks"]:
        index = _nearest_detection(track, centres)
        pose = poses[index] if index is not None else None
        if pose and pose["elongation"] >= MIN_ELONGATION:
            _angles.setdefault(track["id"], deque(maxlen=15)).append(pose["angle_deg"])
        if index is not None and pose:
            track["size_mm"] = (pose["length_mm"], pose["width_mm"])
            if "area_mm2" in pose:
                track["area_mm2"] = pose["area_mm2"]
        plan = info["plan"].get(track["id"])
        if plan is not None:
            angles = _angles.get(track["id"])
            plan["angle_deg"] = mean_angle(angles) if angles else None
            size = track.get("size_mm") or _sizes.get(track["id"])
            plan["size_mm"] = size
            area_mm2 = track.get("area_mm2") or _areas.get(track["id"])
            if area_mm2 is None and size is not None:
                area_mm2 = float(size[0] * size[1])
            if area_mm2 is not None:
                plan["area_mm2"] = float(area_mm2)
            if size is not None:
                plan["length_mm"] = float(size[0])
                plan["obj_length_mm"] = float(max(size[0], size[1]))
                plan["obj_width_mm"] = float(min(size[0], size[1]))
        if track.get("size_mm"):
            _sizes[track["id"]] = track["size_mm"]
        if track.get("area_mm2") is not None:
            _areas[track["id"]] = track["area_mm2"]



def _grip_worker() -> None:
    """Runs grip.choose on queued outlines and stores each track's grip (relative to the outline's centre)."""
    while True:
        job = _grip_jobs.get()
        track_id, polygon_mm, centre, obstacles = job[:4]
        height_map, H_snap = job[4:6] if len(job) >= 6 else (None, None)
        try:
            found = grip.choose(
                polygon_mm, obstacles=obstacles,
                height_map=height_map, H_view_to_mm=H_snap,
            )["grip"]
        except Exception as exc:   # a bad outline must not stop the thread
            print(f"grip for track {track_id} failed: {exc}", flush=True)
            found = None
        with lock:
            state = _grips.get(track_id)
            if state is None:
                continue   # the track went away meanwhile
            state["busy"] = False
            state["tries"] += 1
            if found is not None:
                entry = {"dx_mm": found["x_mm"] - centre[0], "dy_mm": found["y_mm"] - centre[1],
                         "angle_deg": found["angle_deg"], "width_mm": found["width_mm"], "thin": found["thin"]}
                for k in ("depth_used", "depth_kind", "land_max_mm", "max_stone_mm", "heavy_side"):
                    if k in found:
                        entry[k] = found[k]
                state["grip"] = entry


for _wi in range(2):
    threading.Thread(target=_grip_worker, daemon=True, name=f"grip-{_wi}").start()


def _outline_mm(pred: dict) -> np.ndarray:
    """A detection's outline in belt mm: its polygon, or its box when it has none."""
    if pred.get("polygon") is not None:
        pts = np.asarray(pred["polygon"], np.float32).reshape(-1, 2)
    else:
        x, y, w, h = pred["x"], pred["y"], pred["width"] / 2, pred["height"] / 2
        pts = np.float32([[x - w, y - h], [x + w, y - h], [x + w, y + h], [x - w, y + h]])
    return to_belt_mm(pts)


def _queue_grips(info: dict, preds: list, poses: list, centres: np.ndarray, t: float,
                 height_map: np.ndarray | None = None) -> None:
    """Queue the outline of every seen track for grip.choose, with every other detection of the frame
    (outline or box, tracked or not) as obstacles and optional height_map for stone avoidance."""
    h_snap = height_map.copy() if height_map is not None else None
    with lock:
        H_snap = H.copy()
        for store in (_grips, _confs):
            for track_id in [key for key in store if key not in history]:
                del store[track_id]
        urgent, refresh = [], []
        for track in info["tracks"]:
            index = _nearest_detection(track, centres)
            if index is not None:
                _confs.setdefault(track["id"], []).append(float(preds[index].get("confidence", 0.0)))
            if index is None or poses[index] is None or preds[index].get("polygon") is None:
                continue
            state = _grips.setdefault(track["id"], {"grip": None, "tries": 0, "busy": False, "t": -1e9})
            if is_too_small(track.get("size_mm") or _sizes.get(track["id"])):
                state["too_small"] = True
                continue
            if state.get("too_small"):
                state["too_small"] = False
            if state["busy"]:
                continue
            if state["grip"] is None:
                # Pending track without a grip yet: queue immediately (no 1-2 s cooldown between retries!)
                if state["tries"] < GRIP_GIVE_UP:
                    urgent.append((track, index, state))
            elif t - state["t"] >= GRIP_REFRESH_S:
                refresh.append((track, index, state))
        # Never let refreshes stall pending tracks waiting for their first grip
        to_run = urgent if urgent else (refresh if _grip_jobs.empty() else [])
        for track, index, state in to_run:
            obstacles = [_outline_mm(pred) for j, pred in enumerate(preds) if j != index]
            state["busy"], state["t"] = True, t
            _grip_jobs.put((track["id"], _outline_mm(preds[index]), (poses[index]["x_mm"], poses[index]["y_mm"]),
                            obstacles, h_snap, H_snap))


def _apply_grips(info: dict) -> None:
    """Move each plan to its grip point: t_pick shifted by the grip's offset along the belt, y_mm and
    angle_deg the grip's, plus grip_status ("ok", "pending" or "none"), width_mm and thin; and give it
    conf (mean detection confidence over all sightings) and detections (how many). Plans of
    tracks that never had an outline (boxes only) stay at their centre without a grip_status."""
    speed = info["speed"]
    with lock:
        for track in info["tracks"]:
            state = _grips.get(track["id"])
            plan = info["plan"].get(track["id"])
            if plan is not None and _confs.get(track["id"]):
                plan["conf"] = float(np.mean(_confs[track["id"]]))
                plan["detections"] = len(_confs[track["id"]])
            if state and state["grip"]:
                track["grip"] = state["grip"]
            if plan is None:
                continue
            if is_too_small(plan.get("size_mm")) or (state and state.get("too_small")):
                plan["grip_status"] = "too_small"
                continue
            if state is None:
                continue
            g = state["grip"]
            if g is None:
                plan["grip_status"] = "none" if state["tries"] >= GRIP_GIVE_UP and not state["busy"] else "pending"
                continue
            plan["center_t_pick"] = plan["t_pick"]
            plan["center_y_mm"] = plan["y_mm"]
            plan["t_pick"] -= g["dx_mm"] / speed   # the grip point is dx further along: it gets there sooner
            plan["y_mm"] += g["dy_mm"]
            plan["angle_deg"] = g["angle_deg"]
            plan.update(grip_status="ok", width_mm=g["width_mm"], thin=g["thin"])
            for k in ("depth_kind", "land_max_mm", "max_stone_mm", "heavy_side"):
                if k in g:
                    plan[k] = g[k]


def _draw_grip(image: np.ndarray, track: dict) -> None:
    """The open fingertips (magenta: thin grip, orange: wide), closing axis, grip centre, and angle label."""
    at = track["points"][0] if track["points"] else track
    g = track.get("grip")
    if not g:
        if track.get("grip_status") == "none":
            c = to_pixels(np.float32([[at["x_mm"], at["y_mm"]]]))[0]
            _label(image, "no grip", (int(round(c[0])) + 6, int(round(c[1])) - 6), (80, 90, 255), 0.42)
        return
    centre = np.array([at["x_mm"] + g["dx_mm"], at["y_mm"] + g["dy_mm"]])
    a = math.radians(g["angle_deg"])
    along, close = np.array([math.cos(a), math.sin(a)]), np.array([-math.sin(a), math.cos(a)])
    hw, ht = gripper_spec.TOOL_WIDTH_MM / 2, gripper_spec.FINGER_THICK_MM / 2
    color = (255, 0, 255) if g["thin"] else (0, 165, 255)
    jaw_span = gripper_spec.OPEN_GAP_MM / 2
    _mm_line(image, centre - jaw_span * close, centre + jaw_span * close, (0, 255, 255), 1)
    for s in (-1, 1):
        mid = centre + s * (jaw_span + ht) * close
        corners = [mid + sa * hw * along + sb * ht * close for sa, sb in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
        cv2.fillPoly(image, [np.int32(np.round(to_pixels(np.float32(corners))))], color)
    c = to_pixels(np.float32([centre]))[0]
    cx, cy = int(round(c[0])), int(round(c[1]))
    cv2.circle(image, (cx, cy), 4, (0, 255, 255), -1)
    _label(image, f"{g['angle_deg']:+.0f}deg", (cx + 7, cy - 7), (0, 255, 255), 0.44)


def draw_grips_on(image: np.ndarray, info: dict) -> None:
    """Draw planned pickup jaws + angle on the clean camera view (seen tracks + still previews)."""
    for track in info.get("tracks", ()):
        if track.get("seen"):
            _draw_grip(image, track)
    for prev in info.get("previews", ()):
        pose = prev.get("pose")
        if pose and pose.get("elongation", 0.0) >= MIN_ELONGATION:
            _draw_gripper(image, prev["x_mm"], prev["y_mm"], pose["angle_deg"],
                          (pose["length_mm"], pose["width_mm"]), (255, 220, 80))
            c = to_pixels(np.float32([[prev["x_mm"], prev["y_mm"]]]))[0]
            _label(image, f"{pose['angle_deg']:+.0f}deg", (int(round(c[0])) + 7, int(round(c[1])) - 7), (255, 220, 80), 0.42)


def _names_for_tracks(tracks: list, preds: list, centres: np.ndarray) -> dict:
    names = {}
    if not preds:
        return names
    for track in tracks:
        if not track["seen"]:
            continue
        nearest = _nearest_detection(track, centres)
        if nearest is not None:
            names[track["id"]] = preds[nearest].get("class") or preds[nearest].get("class_name") or ""
    return names


PICK_COLOR = (255, 0, 255)


def _label(image: np.ndarray, text: str, origin, color, scale: float = 0.5) -> None:
    origin = tuple(int(v) for v in origin)
    cv2.putText(image, text, origin, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 3, cv2.LINE_AA)
    cv2.putText(image, text, origin, cv2.FONT_HERSHEY_SIMPLEX, scale, color, 1, cv2.LINE_AA)


def _draw_grid(image: np.ndarray, step_mm: float = 100.0) -> None:
    """Belt millimetre grid and the four calibration points, to check the mapping by eye."""
    height, width = image.shape[:2]
    corners = to_belt_mm([[0, 0], [width, 0], [width, height], [0, height]])
    low, high = corners.min(axis=0), corners.max(axis=0)
    if np.any((high - low) / step_mm > 80):
        return
    rect = (0, 0, width, height)
    for axis in (0, 1):
        value = np.floor(low[axis] / step_mm) * step_mm
        while value <= high[axis]:
            ends = [[value, low[1]], [value, high[1]]] if axis == 0 else [[low[0], value], [high[0], value]]
            a, b = (tuple(int(round(v)) for v in point) for point in to_pixels(ends))
            visible, a, b = cv2.clipLine(rect, a, b)
            if visible:
                cv2.line(image, a, b, (95, 95, 95), 1, cv2.LINE_AA)
                start = min(a, b)  # left end, or top end of a vertical line
                _label(image, f"{'x' if axis == 0 else 'y'} {value:.0f}", (start[0] + 3, start[1] + 14), (170, 170, 170), 0.4)
            value += step_mm
    if len(PIXEL_PTS) != 4:
        for point in PIXEL_PTS:
            cv2.circle(image, (int(point[0]), int(point[1])), 2, (0, 200, 255), -1, cv2.LINE_AA)
        return
    quad = np.int32(np.round(PIXEL_PTS)).reshape(-1, 1, 2)
    cv2.polylines(image, [quad], True, (0, 200, 255), 1, cv2.LINE_AA)
    for index, point in enumerate(PIXEL_PTS, start=1):
        cv2.circle(image, (int(point[0]), int(point[1])), 4, (0, 200, 255), -1, cv2.LINE_AA)
        _label(image, str(index), (point[0] + 6, point[1] - 6), (0, 200, 255))


def _draw_pick_line(image: np.ndarray) -> None:
    height, width = image.shape[:2]
    if PICK_ZERO_PX is not None:
        a, b = (tuple(int(round(v)) for v in point) for point in pick_line_pixels(pick_zero_mm()))
        visible, a, b = cv2.clipLine((0, 0, width, height), a, b)
        if visible:
            cv2.line(image, a, b, PICK_COLOR, 1, cv2.LINE_AA)
            _label(image, "zero", (min(a, b)[0] + 8, min(a, b)[1] - 6), PICK_COLOR, 0.5)
        zero = tuple(int(round(v)) for v in PICK_ZERO_PX)
        cv2.drawMarker(image, zero, PICK_COLOR, cv2.MARKER_CROSS, 16, 2, cv2.LINE_AA)
    a, b = (tuple(int(round(v)) for v in point) for point in pick_line_pixels())
    visible, a, b = cv2.clipLine((0, 0, width, height), a, b)
    if not visible:
        return
    cv2.line(image, a, b, PICK_COLOR, 2, cv2.LINE_AA)
    left = min(a, b)
    origin = "zero" if PICK_ZERO_PX is not None else "view"
    _label(image, f"pick line  {origin} +{PICK_DISTANCE_MM:.0f} mm", (left[0] + 8, left[1] - 8), PICK_COLOR)


def _draw_pick_target(image: np.ndarray, plan: dict | None, t: float) -> None:
    """Where on the pick line the object will cross, and in how long."""
    if not plan:
        return
    point = to_pixels([[PICK_LINE_MM, plan["y_mm"]]])[0]
    center = (int(round(point[0])), int(round(point[1])))
    cv2.drawMarker(image, center, PICK_COLOR, cv2.MARKER_DIAMOND, 18, 2, cv2.LINE_AA)
    _draw_gripper(image, PICK_LINE_MM, plan["y_mm"], plan.get("angle_deg"), plan.get("size_mm"), PICK_COLOR)
    label = f"in {plan['t_pick'] - t:.2f} s  y {plan['y_mm']:.0f} mm"
    if plan.get("angle_deg") is not None:
        label += f"  {plan['angle_deg']:+.0f} deg"
    _label(image, label, (center[0] + 14, center[1] + 20), PICK_COLOR, 0.55)


def _draw_belt_axis(image: np.ndarray) -> None:
    # Centred below the text in the top-left corner, so it fits whichever way the belt runs.
    direction = travel_direction() * 90
    anchor = np.array([70.0, 160.0])
    origin = anchor - direction / 2
    end = anchor + direction / 2
    cv2.arrowedLine(image, tuple(np.int32(origin)), tuple(np.int32(end)), (255, 255, 255), 2, tipLength=0.3)
    cv2.putText(image, "belt", tuple(np.int32(end + np.array([8, 6]))), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)


def _draw_track(image: np.ndarray, track: dict, plan: dict | None, name: str | None) -> None:
    if not track["points"]:
        if not track["seen"]:
            return
        pixel = to_pixels([[track["x_mm"], track["y_mm"]]])[0]
        cv2.putText(image, "learning", (int(pixel[0]) + 8, int(pixel[1]) - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1, cv2.LINE_AA)
        return
    pixel = to_pixels([[track["points"][0]["x_mm"], track["points"][0]["y_mm"]]])[0]
    if not _inside(pixel, image.shape):
        return
    center = (int(round(pixel[0])), int(round(pixel[1])))
    cv2.circle(image, center, 8, (0, 170, 255), 2, cv2.LINE_AA)
    if track["seen"]:
        label = name or "object"
        label = f"{label}  {track['seen_for']:.1f}s"
    else:
        label = f"predicted {track['age']:.1f}s"
    if plan and track["seen"]:
        label = f"{label}  pick {plan['t_pick'] - track['points'][0]['t']:.1f}s"
    cv2.putText(image, label, (center[0] + 12, center[1] + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 3, cv2.LINE_AA)
    cv2.putText(image, label, (center[0] + 12, center[1] + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 170, 255), 1, cv2.LINE_AA)


def on_prediction(predictions, video_frame):
    t = video_frame.frame_timestamp.timestamp() - CAMERA_LATENCY_S
    update(t, detection_centres(predictions))
    for track_id, info in pick_plan().items():
        print(
            f"id {track_id}: y={info['y_mm']:.0f} mm, reaches pick line at t={info['t_pick']:.3f} "
            f"(in {info['t_pick'] - t:.2f} s), belt {belt_speed:.1f} mm/s"
        )


if __name__ == "__main__":
    from inference import InferencePipeline

    pipeline = InferencePipeline.init(
        model_id=MODEL_ID,
        api_key=os.environ["ROBOFLOW_API_KEY"],
        video_reference=VIDEO_SOURCE,
        on_prediction=on_prediction,
        max_fps=CAMERA_FPS,
    )
    pipeline.start()
    pipeline.join()
