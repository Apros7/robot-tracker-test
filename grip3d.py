"""Prototype: grips from the Orbbec Gemini 336L's colour + depth aligned to it. Not used by the robot.

  .venv/bin/python grip3d.py capture DIR   colour.png, depth_mm.npy, camera.json (colour intrinsics) into DIR
  .venv/bin/python grip3d.py reference [N S]  empty-belt reference into grip_runs/belt_refs/<time>/
                                           (N frames, one every S s; default 30 consecutive)
  .venv/bin/python grip3d.py record [S]     colour + depth every S s (0.5) into grip_runs/recordings/<time>/ until Ctrl-C
  .venv/bin/python grip3d.py outlines PATH.. SAM's plain vs depth-picked outlines (case folders or
                                           recording frames .../recordings/<rec>/<NNNNNN>) -> grip_runs/outlines/
  .venv/bin/python grip3d.py compare REF..  are references at different belt positions alike (camera error)?
  .venv/bin/python grip3d.py plan DIR...   RF-DETR + SAM on colour.png, belt height map, grips
                                           -> DIR/grips.png (on the colour image), grips_topdown.png, grips.json
grip_cases.py (the touchscreen button) saves cases in the same format and runs plan on each.

Model:
  - The belt: from the empty-belt reference the case names (belt_ref.txt -> grip_runs/belt_refs/<name>/,
    made with `reference` / grip_cases.py's Empty belt button): its plane, a smooth correction for the
    depth camera's own error (`bowl`) and the belt's outline from the empty picture. The belt surface is
    the plane: the belt moves, so its own dips and bumps don't stay at a pixel (operator: they are
    under 2 mm). The empty belt read up to +3 / -1 mm off the plane in rings around the image centre,
    which looks like the camera's error, not the belt's, so `bowl` (a few-term polynomial in the
    pixel's viewing direction, too smooth to follow belt bumps) is fitted to it and subtracted.
    Whether it really is the camera's: `compare` references taken at different belt positions.
    Without a reference: a plane fitted to the blue pixels of the case itself (unreliable on a crowded belt).
  - Every pixel goes onto a 1 mm grid in that plane with its height above it; metal where the
    detector saw it, outlined by SAM with depth (load_outliner, "neg": SAM's 3 candidates per box with
    'not this' points on blobs over STONE_MM, plus its plain answer; least belt-blue, tall and
    outside-the-box wins).
  - occupied = metal or above the belt: higher than OBJ_REF_MM with a reference, OBJ_MM without;
    unknown = no depth (shadow next to tall things).
  - A grip = centre + closing direction. Open fingers (THICK x WIDTH) land at +-OPEN/2: their footprint
    plus CLEAR_MM must be free (not occupied, not unknown).
  - Closing pushes loose things together, so per line across the fingers the clamp length is the
    sum of everything occupied on it; the fingers stop at the longest line. Metal is held on the
    lines within EVEN_MM of that; it must be held over at least HOLD_MM of the finger width.
  - Clean (only metal between the fingers) beats mixed; then nearer the middle of the piece along its
    length (grip.along_middle), then a shorter clamp.
"""
import json
import math
import sys
import time
from pathlib import Path

import cv2
import numpy as np

OPEN_MM = 75.0     # between the open fingers' inner faces
THICK_MM = 4.0     # finger thickness in the closing direction
WIDTH_MM = 16.0    # finger width along the gripped section
CLEAR_MM = 2.0     # free belt around each landing finger
MARGIN_MM = 5.0    # the clamp stays this far inside each open finger
EVEN_MM = 3.0      # a line within this of the longest clamp line counts as held
HOLD_MM = 8.0      # metal held over at least this much of the finger width
OBJ_MM = 5.0       # without a reference: higher than this above the belt = something there
OBJ_REF_MM = 3.0   # with a reference: higher than this above plane + bowl = something there. Single
                   # frames of the moving empty belt (2026-11-24_15-33-01): 0.15 % of pixels above 3 mm,
                   # 0.5 % above 2.5, 1.6 % above 2, in patches (not specks, so a 3x3 opening barely helps)
REF_FRAMES = 30    # depth frames averaged for an empty-belt reference (2 s at 15 fps)
BELT_NEAR_MM = 20.0  # empty-belt reference: pixels further than this from a first plane fit are not belt (hull, plane, bowl)
REFS = Path(__file__).resolve().parent / "grip_runs" / "belt_refs"
METAL_MAX_MM = 15.0  # SAM metal pixels higher than this are taken as something else (stone under the outline)
BELT_PART = 0.2     # blue parts at least this share of the largest one count as belt
STEP_MM = 2
ANGLE_STEP = 10


def open_camera():
    """Start colour 1280x800 RGB + depth 1280x800 at 15 fps. -> (pipeline, AlignFilter to colour, camera dict)."""
    import pyorbbecsdk as ob
    pipe = ob.Pipeline()
    cfg = ob.Config()
    cp = pipe.get_stream_profile_list(ob.OBSensorType.COLOR_SENSOR).get_video_stream_profile(1280, 800, ob.OBFormat.RGB, 15)
    cfg.enable_stream(cp)
    cfg.enable_stream(pipe.get_stream_profile_list(ob.OBSensorType.DEPTH_SENSOR).get_video_stream_profile(1280, 800, ob.OBFormat.Y16, 15))
    cfg.set_frame_aggregate_output_mode(ob.OBFrameAggregateOutputMode.FULL_FRAME_REQUIRE)
    pipe.enable_frame_sync()
    pipe.start(cfg)
    i, k = cp.get_intrinsic(), cp.get_distortion()
    cam = {"fx": i.fx, "fy": i.fy, "cx": i.cx, "cy": i.cy,
           "dist": [k.k1, k.k2, k.p1, k.p2, k.k3, k.k4, k.k5, k.k6]}
    return pipe, ob.AlignFilter(align_to_stream=ob.OBStreamType.COLOR_STREAM), cam


def read_pair(pipe, align):
    """The next frame pair: (colour BGR uint8, depth float32 mm with 0 = none), or None."""
    fs = pipe.wait_for_frames(1000)
    fs = fs and align.process(fs)
    if not fs:
        return None
    fs = fs.as_frame_set()
    c, d = fs.get_color_frame(), fs.get_depth_frame()
    if not c or not d:
        return None
    rgb = np.asanyarray(c.get_data()).reshape(c.get_height(), c.get_width(), 3)
    depth = np.frombuffer(d.get_data(), np.uint16).reshape(d.get_height(), d.get_width()).astype(np.float32) * d.get_depth_scale()
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), depth


def median_depth(depths) -> np.ndarray:
    """Per-pixel median of depth frames (mm), ignoring 0 (no depth); 0 where no frame had depth."""
    stack = np.stack(depths).astype(np.float32)
    stack[stack == 0] = np.nan
    with np.errstate(all="ignore"):
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            med = np.nanmedian(stack, axis=0)
    return np.nan_to_num(med, nan=0.0).astype(np.float32)


def save_case(out: Path, colour, depths, cam):
    """colour.png, depth_mm.npy (median of `depths`), camera.json into `out`."""
    out.mkdir(parents=True, exist_ok=True)
    depth = median_depth(depths)
    cv2.imwrite(str(out / "colour.png"), colour)
    np.save(out / "depth_mm.npy", depth)
    (out / "camera.json").write_text(json.dumps(cam))
    ref = latest_reference()
    if ref:
        (out / "belt_ref.txt").write_text(ref.name + "\n")
    return depth


def blue_mask(colour: np.ndarray) -> np.ndarray:
    """Belt-blue pixels (bool) of a BGR image."""
    hsv = cv2.cvtColor(colour, cv2.COLOR_BGR2HSV)
    return (hsv[..., 0] > 95) & (hsv[..., 0] < 125) & (hsv[..., 1] > 120)


def latest_reference() -> Path | None:
    """The newest empty-belt reference folder in REFS, or None."""
    refs = sorted(d for d in REFS.glob("*") if (d / "ref.json").exists()) if REFS.exists() else []
    return refs[-1] if refs else None


def bowl_terms(R) -> np.ndarray:
    """Terms of the camera-error surface for rays R (..., 3): 1, x, y, x², xy, y², (x² + y²)² with
    x, y = the ray's X/Z, Y/Z. -> (..., 7)."""
    x, y = R[..., 0], R[..., 1]
    return np.stack([np.ones_like(x), x, y, x * x, x * y, y * y, (x * x + y * y) ** 2], -1)


def fit_bowl(h, R, mask) -> np.ndarray:
    """Least-squares bowl coefficients (mm) for heights h above the plane at the pixels in mask."""
    return np.linalg.lstsq(bowl_terms(R[mask]), h[mask], rcond=None)[0]


def make_reference(out: Path, colour, depths, cam) -> dict:
    """Empty-belt reference from depth frames (mm, 0 = none) and a colour frame, saved in `out`:
    depth_mm.npy (per-pixel median), belt.png (the belt's pixels: convex hull of the blue ones),
    colour.png, camera.json, ref.json (plane n, p0 in camera mm; bowl coefficients; stats).
    Returns ref.json's content."""
    out.mkdir(parents=True, exist_ok=True)
    depth = median_depth(depths)
    blue = blue_mask(colour)
    R, _ = rays(cam, depth.shape)
    P = R * depth[..., None]
    eroded = cv2.erode(blue.astype(np.uint8), np.ones((7, 7), np.uint8)).astype(bool) & (depth > 0)
    # Blue aluminium profiles cross the view and touch the belt in the image (2026-11-26), so the hull of
    # all blue ran down to the floor: the belt is the blue within BELT_NEAR_MM of a first plane fit.
    n, p0, _ = fit_plane(P, eroded)
    near = blue & (depth > 0) & (np.abs((P - p0) @ n) < BELT_NEAR_MM)
    nlab, lab, stats, _ = cv2.connectedComponentsWithStats(cv2.morphologyEx(near.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8)))
    big = (lab == 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))).astype(np.uint8)
    belt = np.zeros_like(big)
    cv2.fillConvexPoly(belt, cv2.convexHull(cv2.findNonZero(big)), 1)
    n, p0, sd = fit_plane(P, (belt > 0) & eroded)
    h = (P - p0) @ n
    # The hull also takes in a few pixels past the belt's end that see the floor ~580 mm lower
    # (2026-11-26: 0.3 %, enough to wreck the least-squares bowl): left out of the fit and the stats.
    inb = (belt > 0) & (depth > 0) & (np.abs(h) < BELT_NEAR_MM)
    bowl = fit_bowl(h, R, inb)
    res = h[inb] - bowl_terms(R[inb]) @ bowl
    info = {"n": n.tolist(), "p0": p0.tolist(), "bowl": bowl.tolist(), "frames": len(depths),
            "plane_sd_mm": round(sd, 2), "distance_mm": round(float(abs(p0 @ n)), 1),
            "belt_valid": round(float(inb.sum() / max(belt.sum(), 1)), 3),
            "off_plane_p1_p99_mm": [round(float(v), 1) for v in np.percentile(h[inb], [1, 99])],
            "off_bowl_p1_p99_mm": [round(float(v), 1) for v in np.percentile(res, [1, 99])],
            "off_bowl_sd_mm": round(float(res.std()), 2),
            "above_obj_ref_pct": round(float(100 * np.mean(res > OBJ_REF_MM)), 3)}
    np.save(out / "depth_mm.npy", depth)
    cv2.imwrite(str(out / "belt.png"), belt * 255)
    cv2.imwrite(str(out / "colour.png"), colour)
    (out / "camera.json").write_text(json.dumps(cam))
    (out / "ref.json").write_text(json.dumps(info, indent=1))
    return info


STONE_MM = 8.0      # outline picking: higher than this above the belt counts as not metal (stone). 15 gave
                    # no 'not this' points on the smaller stones (2026-11-24 outlines); a flat bar thicker
                    # than this would get points on itself (none seen yet)
NEG_POINTS = 6      # outline picking: at most this many 'not this' points on tall blobs per box
NEG_MIN_PX = 150    # ... on tall blobs at least this many pixels big


OUTSIDE_W = 2.0     # pick_mask: weight of the share of a candidate outside its (padded) box
BOX_PAD = 0.1       # ... the box padded by this share of its size (at least 10 px) on each side


def pick_mask(masks, scores, height, blue, tall, box=None) -> tuple[int, list[float]]:
    """Index of the SAM candidate most like the detected metal, and each one's cost: share of
    belt-blue pixels + share of pixels with depth higher than STONE_MM (`tall`) + OUTSIDE_W x share
    outside the detector's box (x1, y1, x2, y2, padded by BOX_PAD) - 0.1 x SAM's score; under
    30 px = 9 (rejected). The box term: every candidate the operator found worse than plain SAM
    (3 of 11, 2026-11-24 review) spilled far outside the box onto stones."""
    if box is not None:
        x1, y1, x2, y2 = box
        px, py = max(10.0, BOX_PAD * (x2 - x1)), max(10.0, BOX_PAD * (y2 - y1))
        inbox = np.zeros(masks.shape[1:], bool)
        inbox[max(0, int(y1 - py)):int(y2 + py) + 1, max(0, int(x1 - px)):int(x2 + px) + 1] = True
    cost = []
    for m, sc in zip(masks, scores):
        area = int(m.sum())
        if area < 30:
            cost.append(9.0)
            continue
        known = m & ~np.isnan(height)
        tall_share = float(tall[known].mean()) if known.any() else 0.0
        outside = float((m & ~inbox).sum() / area) if box is not None else 0.0
        cost.append(float(blue[m].mean()) + tall_share + OUTSIDE_W * outside - 0.1 * float(sc))
    return int(np.argmin(cost)), cost


def load_outliner():
    """SAM2 (live.SAM_WEIGHTS) for outlines with depth: outline(colour, preds, height, blue, mode) sets
    each pred's "polygon" (image px) and "sam" (what was chosen). outline.set_image(colour, height) +
    outline.candidates(box, mode) give SAM's raw options (sam_review.py shows them). preds as from live.load_rfdetr(sam=False).
    height: mm above the belt per pixel (nan = no depth); blue: belt-blue pixels. mode:
      "first"  SAM's single answer for the box (what live.py does),
      "pick"   SAM's 3 candidates for the box; the one with the least belt-blue + the least share
               higher than STONE_MM (metal is thin, stones stand tall) wins, SAM's own score breaks ties,
      "neg"    SAM's 3 candidates with 'not this' points on the tall blobs (> STONE_MM) inside the box,
               plus its plain answer; pick_mask chooses (box term: candidates spilling out lose)."""
    import live
    from ultralytics import SAM

    model = SAM(str(live.SAM_WEIGHTS))
    device = live.torch_device()
    state = {}

    def set_image(colour, height):
        """Encode the picture once and find its tall blobs; later candidates() calls use them."""
        if "ready" not in state:   # first call sets up Ultralytics' predictor
            model(colour, bboxes=[[0, 0, 10, 10]], imgsz=live.SAM_IMGSZ, device=device, verbose=False)
            state["ready"] = True
        model.predictor.set_image(colour)
        tall = np.nan_to_num(height, nan=0.0) > STONE_MM
        state.update(shape=colour.shape[:2], height=height, tall=tall,
                     blobs=cv2.connectedComponentsWithStats(tall.astype(np.uint8)))

    def neg_points(box) -> list:
        """'not this' points (image px) on the tall blobs inside box (x1, y1, x2, y2)."""
        x1, y1, x2, y2 = box
        nlab, lab, stats, cents = state["blobs"]
        inside = [i for i in range(1, nlab) if stats[i, cv2.CC_STAT_AREA] >= NEG_MIN_PX
                  and x1 <= cents[i][0] <= x2 and y1 <= cents[i][1] <= y2]
        pts = []
        for i in sorted(inside, key=lambda i: -stats[i, cv2.CC_STAT_AREA])[:NEG_POINTS]:
            cx, cy = cents[i]
            if lab[int(cy), int(cx)] != i:   # centroid off the blob (a C shape): its highest pixel
                ys, xs = np.nonzero(lab == i)
                k = int(np.argmax(state["height"][ys, xs]))
                cx, cy = xs[k], ys[k]
            pts.append([float(cx), float(cy)])
        return pts

    def candidates(box, mode):
        """SAM's masks (bool, image size), scores and the 'not this' points used, for one box on the
        picture given to set_image. mode "first": SAM's single answer; "pick": its 3 candidates;
        "neg": its 3 candidates with neg_points."""
        pts = neg_points(box) if mode == "neg" else []
        kw = {"points": [pts], "labels": [[0] * len(pts)]} if pts else {}
        pr = model.predictor
        masks, boxes = pr.inference_features(pr.features, src_shape=state["shape"], bboxes=[list(box)],
                                             multimask_output=(mode != "first"), **kw)
        if masks is None:
            return np.zeros((0,) + state["shape"], bool), np.zeros(0), pts
        return masks.cpu().numpy(), boxes[:, 4].cpu().numpy(), pts

    def outline(colour, preds, height, blue, mode="neg"):
        if not preds:
            return preds
        set_image(colour, height)
        for p in preds:
            box = (p["x"] - p["width"] / 2, p["y"] - p["height"] / 2, p["x"] + p["width"] / 2, p["y"] + p["height"] / 2)
            masks, scores, pts = candidates(box, mode)
            if mode == "neg":   # plain SAM's answer competes too (last; chosen when the hints made things worse)
                first, first_sc, _ = candidates(box, "first")
                masks, scores = np.concatenate([masks, first]), np.concatenate([scores, first_sc])
            if not len(masks):
                p["polygon"], p["sam"] = None, {"mode": mode, "why": "no mask"}
                continue
            best, info = 0, {"mode": mode, "neg_points": len(pts)}
            if mode != "first":
                best, cost = pick_mask(masks, scores, height, blue, state["tall"], box)
                info["costs"] = [round(c, 3) for c in cost]
                info["plain"] = mode == "neg" and best == len(masks) - 1
            info["chosen"] = best
            p["polygon"] = live.mask_outline(masks[best])
            p["sam"] = info
        return preds

    outline.set_image, outline.candidates, outline.state = set_image, candidates, state
    return outline


def load_case_or_frame(path: Path):
    """(colour BGR, depth mm, camera dict, reference name or None, name) from a case folder
    (colour.png, depth_mm.npy) or a recording frame path grip_runs/recordings/<rec>/<NNNNNN>."""
    if (path / "colour.png").exists():
        ref = path / "belt_ref.txt"
        return (cv2.imread(str(path / "colour.png")), np.load(path / "depth_mm.npy"),
                json.loads((path / "camera.json").read_text()),
                ref.read_text().strip() if ref.exists() else None, path.name)
    rec, k = path.parent, path.name
    ref = rec / "belt_ref.txt"
    depth = cv2.imread(str(rec / "depth" / f"{k}.png"), cv2.IMREAD_UNCHANGED).astype(np.float32) / 4
    return (cv2.imread(str(rec / "colour" / f"{k}.jpg")), depth, json.loads((rec / "camera.json").read_text()),
            ref.read_text().strip() if ref.exists() else None, f"{rec.name}_{k}")


def compare_outlines(paths, out_dir: Path) -> list[str]:
    """Before/after outlines: for each case folder or recording frame, an image with SAM's plain
    answer ("first"), depth-picked ("pick") and depth-picked with 'not this' points ("neg") side by
    side (belt columns only) into out_dir/<name>.jpg. Returns one line per picture."""
    import live
    predict = live.load_rfdetr(sam=False)[0]
    outline = load_outliner()
    out_dir.mkdir(parents=True, exist_ok=True)
    lines = []
    for path in paths:
        colour, depth, cam, ref, name = load_case_or_frame(Path(path))
        bf = belt_frame(colour, depth, cam, ref)
        dets = predict(colour, 0.4)
        cols = np.nonzero(bf["belt_img"].any(axis=0))[0]
        x0, x1 = (max(0, cols[0] - 40), min(colour.shape[1], cols[-1] + 40)) if len(cols) else (0, colour.shape[1])
        panels = []
        for mode in ("first", "pick", "neg"):
            preds = outline(colour, [dict(d) for d in dets], bf["height"], bf["blue_any"], mode)
            img = colour.copy()
            for k, p in enumerate(preds):
                bx1, by1 = int(p["x"] - p["width"] / 2), int(p["y"] - p["height"] / 2)
                bx2, by2 = int(p["x"] + p["width"] / 2), int(p["y"] + p["height"] / 2)
                cv2.rectangle(img, (bx1, by1), (bx2, by2), (255, 255, 255), 1)
                if p["polygon"] is not None:
                    poly = p["polygon"].astype(np.int32)
                    over = img.copy()
                    cv2.fillPoly(over, [poly], (0, 255, 0))
                    img = cv2.addWeighted(over, 0.35, img, 0.65, 0)
                    cv2.polylines(img, [poly], True, (0, 255, 0), 2)
            cv2.putText(img, mode, (x0 + 8, 30), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 0), 4)
            cv2.putText(img, mode, (x0 + 8, 30), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2)
            panels.append(img[:, x0:x1])
        cv2.imwrite(str(out_dir / f"{name}.jpg"), np.hstack(panels), [cv2.IMWRITE_JPEG_QUALITY, 90])
        lines.append(f"{name}: {len(dets)} detections ({bf['source']})")
    return lines


MIN_FREE_GB = 1.5   # record() stops by itself below this much free disk


def record(out: Path, every_s: float = 0.5):
    """Record colour + aligned depth every `every_s` s into `out` until SIGINT/SIGTERM or the disk
    falls under MIN_FREE_GB: colour/NNNNNN.jpg (quality 95), depth/NNNNNN.png (uint16, depth mm x 4,
    0 = none), frames.csv (index, unix time), camera.json, belt_ref.txt (the newest reference).
    For training data from the running belt (operator 2026-11-24: belt 75 %, 2 per s)."""
    import shutil
    import signal
    stop = []
    signal.signal(signal.SIGTERM, lambda *_: stop.append(1))
    signal.signal(signal.SIGINT, lambda *_: stop.append(1))
    (out / "colour").mkdir(parents=True, exist_ok=True)
    (out / "depth").mkdir(exist_ok=True)
    pipe, align, cam = open_camera()
    (out / "camera.json").write_text(json.dumps(cam))
    ref = latest_reference()
    if ref:
        (out / "belt_ref.txt").write_text(ref.name + "\n")
    log = open(out / "frames.csv", "w")
    log.write("index,time\n")
    k, got, next_t = 0, 0, 0.0
    try:
        while not stop:
            pair = read_pair(pipe, align)
            if pair is None:
                continue
            got += 1
            t = time.time()
            if got <= 15 or t < next_t:
                continue
            next_t = t + every_s
            colour, depth = pair
            cv2.imwrite(str(out / "colour" / f"{k:06d}.jpg"), colour, [cv2.IMWRITE_JPEG_QUALITY, 95])
            cv2.imwrite(str(out / "depth" / f"{k:06d}.png"), np.round(depth * 4).astype(np.uint16))
            log.write(f"{k},{t:.3f}\n")
            log.flush()
            k += 1
            if k % 20 == 0:
                free = shutil.disk_usage(out).free / 1e9
                print(f"{k} frames, {free:.1f} GB free", flush=True)
                if free < MIN_FREE_GB:
                    print("disk nearly full: stopping", flush=True)
                    break
    finally:
        pipe.stop()
        log.close()
        print(f"stopped after {k} frames", flush=True)


def compare(refs) -> list[str]:
    """For empty-belt references taken at different belt positions: how alike their deviations from
    their own plane are, pixel for pixel (correlation; sd of the difference) and how much is left
    after each one's bowl. Same pattern in every one = the camera's error; one that moves = the belt."""
    maps = []
    for r in refs:
        info = json.loads((r / "ref.json").read_text())
        depth = np.load(r / "depth_mm.npy")
        R, _ = rays(json.loads((r / "camera.json").read_text()), depth.shape)
        n, p0 = np.array(info["n"]), np.array(info["p0"])
        ok = (cv2.imread(str(r / "belt.png"), cv2.IMREAD_GRAYSCALE) > 0) & (depth > 0)
        maps.append((r.name, np.where(ok, (R * depth[..., None] - p0) @ n, np.nan), R, ok))
    lines = []
    for name, h, R, ok in maps:
        res = h[ok] - bowl_terms(R[ok]) @ fit_bowl(h, R, ok)
        lines.append(f"{name}: off plane sd {np.nanstd(h[ok]):.2f} mm, after its bowl sd {res.std():.2f} mm")
    for i in range(len(maps)):
        for j in range(i + 1, len(maps)):
            (ni, hi, _, oki), (nj, hj, _, okj) = maps[i], maps[j]
            both = oki & okj
            c = np.corrcoef(hi[both], hj[both])[0, 1]
            lines.append(f"{ni} vs {nj}: correlation {c:.2f}, difference sd {np.std(hi[both] - hj[both]):.2f} mm")
    return lines


def reference(out: Path, count: int = REF_FRAMES, every_s: float = 0.0):
    """Capture an empty-belt reference into `out` from the camera: `count` depth frames, one per
    `every_s` seconds (0 = consecutive frames). With the belt running and every_s 1, its own bumps
    average out (operator's way for the demo, 2026-11-24: 30 frames at 1 per s, belt at 100 %).
    The single frames are kept in frames.npz (`depth_x4`: uint16, depth mm x 4) for `compare_frames`."""
    pipe, align, cam = open_camera()
    got, t0, colour, depths, next_t = 0, time.time(), None, [], 0.0
    while len(depths) < count and time.time() - t0 < count * max(every_s, 0.1) + 30:
        pair = read_pair(pipe, align)
        if pair is None:
            continue
        got += 1
        if got > 15 and time.time() >= next_t:   # skip the first second (exposure)
            colour = pair[0]
            depths.append(pair[1])
            next_t = time.time() + every_s
            print(f"frame {len(depths)}/{count}", flush=True)
    pipe.stop()
    info = make_reference(out, colour, depths, cam)
    info["every_s"] = every_s
    (out / "ref.json").write_text(json.dumps(info, indent=1))
    np.savez_compressed(out / "frames.npz", depth_x4=np.round(np.stack(depths) * 4).astype(np.uint16))
    print(json.dumps({k: v for k, v in info.items() if k not in ("n", "p0", "bowl")}, indent=1))


def capture(out: Path):
    pipe, align, cam = open_camera()
    got, t0, colour, depths = 0, time.time(), None, []
    while got < 25 and time.time() - t0 < 20:
        pair = read_pair(pipe, align)
        if pair is None:
            continue
        got += 1
        if got > 15:   # exposure settled; keep the last 10 depth frames for a median
            colour = pair[0]
            depths.append(pair[1])
    pipe.stop()
    depth = save_case(out, colour, depths, cam)
    print(f"captured {len(depths)} depth frames (median), depth valid {(depth > 0).mean():.1%}")


def rays(cam, shape):
    """Per pixel the undistorted ray (x, y, 1) in the colour camera frame."""
    h, w = shape
    K = np.array([[cam["fx"], 0, cam["cx"]], [0, cam["fy"], cam["cy"]], [0, 0, 1]])
    uv = np.stack(np.meshgrid(np.arange(w), np.arange(h)), -1).reshape(-1, 1, 2).astype(np.float64)
    xy = cv2.undistortPoints(uv, K, np.array(cam["dist"])).reshape(h, w, 2)
    return np.dstack([xy, np.ones((h, w))]), K


def fit_plane(P, sel):
    """Least squares plane through P[sel], 5 rounds of dropping points more than 3 robust sigmas
    (1.4826 x median absolute residual, at least 1 mm) off it. -> (n toward camera, p0, residual sd of the kept points).
    Robust because blue pixels next to stones can carry the stone's depth (sd 7.5 mm with a 3-sigma cut, 2026-11-24)."""
    pts = P[sel]
    for _ in range(5):
        c = pts.mean(0)
        n = np.linalg.svd(pts - c, full_matrices=False)[2][2]
        r = (pts - c) @ n
        pts = pts[np.abs(r) < max(3 * 1.4826 * np.median(np.abs(r)), 1.0)]
    sd = float(((pts - pts.mean(0)) @ n).std())
    if n[2] > 0:   # camera at origin looking +z: normal toward the camera has n.z < 0
        n = -n
    return n, c, sd


def belt_frame(colour, depth, cam, ref_name=None) -> dict:
    """The belt for one picture: rays R and K, 3D points P (camera mm), valid (has depth), blue_any /
    blue (belt-blue, eroded blue with depth), plane n p0 (+ sd), bowl (mm per pixel or 0), thr
    (per-pixel 'something there' height, mm), belt_img (the belt's pixels), source (text), and
    height (mm above plane + bowl per pixel, nan without depth). From the reference `ref_name` in
    REFS when it exists, else a plane fitted to the blue of this picture."""
    R, K = rays(cam, depth.shape)
    valid = depth > 0
    P = R * depth[..., None]
    blue_any = blue_mask(colour)
    blue = cv2.erode(blue_any.astype(np.uint8), np.ones((7, 7), np.uint8)).astype(bool) & valid   # away from object edges
    ref = REFS / ref_name if ref_name else None
    if ref is not None and (ref / "ref.json").exists():
        info = json.loads((ref / "ref.json").read_text())
        n, p0, sd = np.array(info["n"]), np.array(info["p0"]), info["plane_sd_mm"]
        bowl = bowl_terms(R) @ np.array(info["bowl"]) if "bowl" in info else 0.0
        thr = np.full(depth.shape, OBJ_REF_MM)
        belt_img = cv2.imread(str(ref / "belt.png"), cv2.IMREAD_GRAYSCALE) > 0
        source = f"reference {ref.name}"
    else:
        n, p0, sd = fit_plane(P, blue)
        bowl, thr, belt_img = 0.0, np.full(depth.shape, OBJ_MM), blue
        source = "plane fitted to this picture (no empty-belt reference)"
    height = np.where(valid, (P - p0) @ n - bowl, np.nan)
    return {"R": R, "K": K, "P": P, "valid": valid, "blue_any": blue_any, "blue": blue, "n": n, "p0": p0,
            "sd": sd, "bowl": bowl, "thr": thr, "belt_img": belt_img, "source": source, "height": height}


def plan(folder: Path, predict=None, outline=None) -> list[str]:
    """Grips for the case in `folder`; writes grips.png, grips_topdown.png, grips.json there and
    returns one summary line per detection. `predict` = live.load_rfdetr(sam=False)[0] and `outline`
    = load_outliner() (both loaded if None): boxes from RF-DETR, outlines from SAM with depth ("neg")."""
    import grip

    colour = cv2.imread(str(folder / "colour.png"))
    depth = np.load(folder / "depth_mm.npy")
    cam = json.loads((folder / "camera.json").read_text())
    H, W = depth.shape
    ref_txt = folder / "belt_ref.txt"
    bf = belt_frame(colour, depth, cam, ref_txt.read_text().strip() if ref_txt.exists() else None)
    R, K, P, valid, blue_any, blue = bf["R"], bf["K"], bf["P"], bf["valid"], bf["blue_any"], bf["blue"]
    n, p0, sd, bowl, thr, belt_img, source = (bf[k] for k in ("n", "p0", "sd", "bowl", "thr", "belt_img", "source"))
    # In-plane axes: a ~ image right, b ~ image down.
    a = np.array([1.0, 0, 0]) - n[0] * n
    a /= np.linalg.norm(a)
    b = np.cross(n, a)
    if b[1] < 0:
        b = -b
    # Points on the belt plane straight through each pixel's ray (used where depth is missing).
    t = (p0 @ n) / (R @ n)
    Pb = R * t[..., None]
    Q = np.where(valid[..., None], P, Pb)
    hgt = bf["height"]
    ua, ub = (Q - p0) @ a, (Q - p0) @ b
    # Grid limited to the belt (+ 60 mm) in plane mm.
    ba, bb = ua[belt_img], ub[belt_img]
    a0, a1 = np.percentile(ba, 0.5) - 60, np.percentile(ba, 99.5) + 60
    b0, b1 = np.percentile(bb, 0.5) - 60, np.percentile(bb, 99.5) + 60
    gw, gh = int(a1 - a0) + 1, int(b1 - b0) + 1
    gi = np.round(ub - b0).astype(int)
    gj = np.round(ua - a0).astype(int)
    inside = (gi >= 0) & (gi < gh) & (gj >= 0) & (gj < gw)
    height = np.full((gh, gw), -np.inf)
    ok = inside & valid
    np.maximum.at(height, (gi[ok], gj[ok]), hgt[ok])
    above = np.zeros((gh, gw), np.uint8)
    np.maximum.at(above, (gi[ok], gj[ok]), (hgt[ok] > thr[ok]).astype(np.uint8))
    beltcells = np.zeros((gh, gw), np.uint8)
    beltcells[gi[inside & belt_img], gj[inside & belt_img]] = 1
    # The belt = the convex hull of its big blue parts (blue only shows between the objects on it, and a
    # long piece across the belt splits it: 2026-11-24_14-41-50 had two halves of 80k and 73k px).
    # Parts under BELT_PART of the largest (blue bits beside the belt) are left out.
    nlab, lab, stats, _ = cv2.connectedComponentsWithStats(cv2.morphologyEx(beltcells, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8)))
    areas = stats[1:, cv2.CC_STAT_AREA]
    big = np.isin(lab, 1 + np.nonzero(areas >= BELT_PART * areas.max())[0]).astype(np.uint8)
    beltcells = np.zeros_like(beltcells)
    cv2.fillConvexPoly(beltcells, cv2.convexHull(cv2.findNonZero(big)), 1)
    known = np.isfinite(height)
    # One-cell gaps (pixel pitch vs grid): take the neighbours' max.
    hfill = cv2.dilate(np.where(known, height, -1e6).astype(np.float32), np.ones((3, 3), np.uint8))
    height = np.where(known, height, np.where(hfill > -1e5, hfill, -np.inf))
    above = np.where(known, above, cv2.dilate(above, np.ones((3, 3), np.uint8)))
    known = np.isfinite(height)

    if predict is None:
        import live
        predict = live.load_rfdetr(sam=False)[0]
    if outline is None:
        outline = load_outliner()
    dets = outline(colour, predict(colour, 0.4), bf["height"], blue_any, "neg")
    lines = [f"belt {abs(p0 @ n):.0f} mm away ({source}), plane residual {sd:.1f} mm, {len(dets)} detections"]
    pieces = []
    metal = np.zeros((gh, gw), np.uint8)
    for k, p in enumerate(dets):
        if p["polygon"] is None:
            continue
        m = np.zeros((H, W), np.uint8)
        cv2.fillPoly(m, [p["polygon"].astype(np.int32)], 1)
        sel = (m > 0) & inside & ~blue_any   # SAM's outline also covers belt between metal and stones
        g = np.zeros((gh, gw), np.uint8)
        g[gi[sel], gj[sel]] = 1
        g = cv2.morphologyEx(g, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
        tall = known & (height > METAL_MAX_MM)
        cut = int((g.astype(bool) & tall).sum())
        g[tall] = 0
        # keep the largest connected part after the cut
        nlab, lab, stats, _ = cv2.connectedComponentsWithStats(g)
        if nlab < 2:
            continue
        g = (lab == 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))).astype(np.uint8)
        cy, cx = np.argwhere(g).mean(0)
        on_belt = bool(beltcells[int(cy), int(cx)])
        pieces.append({"k": k, "mask": g, "conf": p["confidence"], "cut_mm2": cut, "on_belt": on_belt})
        if on_belt:
            metal |= g
    occupied = (metal > 0) | (known & (above > 0))
    blocked = occupied | ~known | (beltcells == 0)   # a finger can't land on anything, a hole, or off the belt
    grips = []
    for piece in pieces:
        if not piece["on_belt"]:
            piece["grip"] = None
            piece["why"] = "off the belt"
            continue
        piece["grip"], piece["why"] = search(piece["mask"], metal, occupied, blocked, grip.along_middle(piece["mask"]))
        if piece["grip"]:
            g = piece["grip"]
            g["x_mm"], g["y_mm"] = g["gx"] + a0, g["gy"] + b0
            grips.append(g)
    draw(folder, colour, pieces, (a0, b0), (p0, n, a, b), K, cam, height, metal, occupied, known, beltcells)
    (folder / "grips.json").write_text(json.dumps(
        [{"det": p["k"], "conf": round(p["conf"], 3), "on_belt": p["on_belt"], "cut_tall_mm2": p["cut_mm2"],
          "why": p["why"], "grip": p["grip"]} for p in pieces], indent=1))
    for p in pieces:
        g = p["grip"]
        line = f"#{p['k']} conf {p['conf']:.2f}: {p['why']}"
        if g:
            line += f", clamp {g['clamp_mm']} mm, metal {g['metal_share']:.0%}, {g['offset_mm']:.0f} mm from the middle"
            if "alt" in g:
                line += f" (mixed option: clamp {g['alt']['clamp_mm']} mm, metal {g['alt']['metal_share']:.0%})"
        lines.append(line)
    (folder / "summary.txt").write_text("\n".join(lines) + "\n")
    return lines


def search(mask, metal, occupied, blocked, middle):
    """Best grip on `mask` (grid cells) or None, and why. Grid = 1 mm, rows = b, cols = a."""
    half = OPEN_MM / 2
    half_w = int(round(WIDTH_MM / 2))
    reach = int(math.ceil(half + THICK_MM + CLEAR_MM))
    cy, cx = np.argwhere(mask).mean(0)
    side = int(math.ceil(math.hypot(*mask.shape))) | 1
    mid = side // 2
    grid = np.arange(side, dtype=np.float32) - mid
    u, v = np.meshgrid(grid, grid)
    counts = {"landing": 0, "too wide": 0, "not held": 0, "candidates": 0}
    best = {}
    for deg in range(0, 180, ANGLE_STEP):
        th = math.radians(deg)
        d, nn = (math.cos(th), math.sin(th)), (-math.sin(th), math.cos(th))
        mx = (cx + u * d[0] + v * nn[0]).astype(np.float32)
        my = (cy + u * d[1] + v * nn[1]).astype(np.float32)

        def rot(img, fill):
            return cv2.remap(img.astype(np.uint8), mx, my, cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=fill)

        rmask, rmetal, rocc, rblk = rot(mask, 0), rot(metal, 0), rot(occupied, 0), rot(blocked, 1)
        rows, cols = np.nonzero(rmask)
        keep = (rows % STEP_MM == 0) & (cols % STEP_MM == 0) & (rows >= reach) & (rows < side - reach) & \
               (cols >= reach) & (cols < side - reach)
        rows, cols = rows[keep], cols[keep]
        if not len(rows):
            continue
        counts["candidates"] += len(rows)
        # Landing: integral image of blocked; each finger's footprint + CLEAR_MM.
        S = cv2.integral(rblk.astype(np.uint8), sdepth=cv2.CV_32S)

        def boxsum(r0, r1, c0, c1):   # inclusive-exclusive
            return S[r1, c1] - S[r0, c1] - S[r1, c0] + S[r0, c0]

        r0, r1 = rows - half_w - int(CLEAR_MM), rows + half_w + int(CLEAR_MM) + 1
        inner = int(round(half))
        left = boxsum(r0, r1, cols - inner - int(THICK_MM + CLEAR_MM), cols - inner + 1)
        right = boxsum(r0, r1, cols + inner, cols + inner + int(THICK_MM + CLEAR_MM) + 1)
        land = (left == 0) & (right == 0)
        counts["landing"] += int((~land).sum())
        # Per line across the fingers: occupied length and metal length between the fingers.
        Co = np.cumsum(rocc, axis=1, dtype=np.int32)
        Cm = np.cumsum(rmetal, axis=1, dtype=np.int32)
        lo, hi = cols - inner, cols + inner - 1
        L, M = [], []
        for kk in range(-half_w, half_w + 1):
            r = rows + kk
            L.append(Co[r, hi] - Co[r, lo])
            M.append(Cm[r, hi] - Cm[r, lo])
        L, M = np.array(L), np.array(M)
        Lmax = L.max(0)
        fits = Lmax <= OPEN_MM - 2 * MARGIN_MM
        counts["too wide"] += int((land & ~fits).sum())
        held = ((M > 0) & (L >= Lmax - EVEN_MM)).sum(0)
        hold = held >= HOLD_MM
        counts["not held"] += int((land & fits & ~hold).sum())
        good = land & fits & hold
        if not good.any():
            continue
        clean = (L.sum(0) == M.sum(0))
        share = M.sum(0) / np.maximum(L.sum(0), 1)
        gu, gv = (cols - mid).astype(float), (rows - mid).astype(float)
        px = cx + gu * d[0] + gv * nn[0]
        py = cy + gu * d[1] + gv * nn[1]
        dist = middle[np.clip(np.round(py).astype(int), 0, mask.shape[0] - 1), np.clip(np.round(px).astype(int), 0, mask.shape[1] - 1)]
        dist = np.where(np.isfinite(dist), dist, 1e4)
        rank0 = np.floor(dist / 10) * 1e7 + Lmax * 1e4 + dist
        for kind, sel in (("clean", good & clean), ("mixed", good & ~clean)):
          rank = np.where(sel, rank0, np.inf)
          i = int(np.argmin(rank))
          if np.isfinite(rank[i]) and (kind not in best or rank[i] < best[kind][0]):
            best[kind] = (rank[i], {"gx": float(px[i]), "gy": float(py[i]), "close_deg": deg,
                              "angle_deg": float(deg + 90 if deg + 90 <= 90 else deg - 90),
                              "kind": "clean" if clean[i] else "mixed", "clamp_mm": int(Lmax[i]),
                              "metal_share": round(float(share[i]), 2), "held_mm": int(held[i]),
                              "offset_mm": round(float(dist[i]), 1)})
    if not best:
        why = max((k for k in counts if k != "candidates"), key=counts.get)
        return None, f"no grip ({counts['candidates']} tried; most failed: {why})"
    main = best.get("clean", best.get("mixed"))[1]
    if "clean" in best and "mixed" in best:
        main["alt"] = best["mixed"][1]
    return main, main["kind"]


def draw(folder, colour, pieces, origin, frame, K, cam, height, metal, occupied, known, beltcells):
    a0, b0 = origin
    p0, n, a, b = frame
    dist = np.array(cam["dist"])

    def to_px(pts):   # plane mm (a, b) at height 0 -> image px
        P = p0 + np.outer(pts[:, 0], a) + np.outer(pts[:, 1], b)
        img, _ = cv2.projectPoints(P, np.zeros(3), np.zeros(3), K, dist)
        return img.reshape(-1, 2)

    img = colour.copy()
    top = np.zeros(height.shape + (3,), np.uint8)
    h = np.clip(np.nan_to_num(height, neginf=0) / 40, 0, 1)
    top[:] = cv2.applyColorMap((h * 255).astype(np.uint8), cv2.COLORMAP_TURBO)
    top[~known] = (60, 60, 60)
    top[beltcells == 0] //= 3
    top[metal > 0] = (255, 255, 255)
    for p in pieces:
        poly_cells = cv2.findContours(p["mask"], cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]
        for cnt in poly_cells:
            pts = cnt.reshape(-1, 2).astype(float) + [a0, b0]
            cv2.polylines(img, [np.round(to_px(pts)).astype(np.int32)], True, (0, 255, 0) if p["on_belt"] else (128, 128, 128), 1)
        g = p["grip"]
        cy, cx = np.argwhere(p["mask"]).mean(0)
        for gg in ([g, g["alt"]] if g and "alt" in g else [g]):
            draw_grip(gg, p, img, top, to_px, a0, b0)
        if not g:
            if p["on_belt"]:
                pt = to_px(np.array([[cx + a0, cy + b0]]))[0]
                cv2.putText(img, f"#{p['k']} {p['why']}", (int(pt[0]) + 10, int(pt[1])), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 255), 1)
    cv2.imwrite(str(folder / "grips.png"), img)
    cv2.imwrite(str(folder / "grips_topdown.png"), cv2.resize(top, None, fx=2, fy=2, interpolation=cv2.INTER_NEAREST))


def draw_grip(g, p, img, top, to_px, a0, b0):
        if not g:
            return
        th = math.radians(g["close_deg"])
        d, nn = np.array([math.cos(th), math.sin(th)]), np.array([-math.sin(th), math.cos(th)])
        c = np.array([g["gx"], g["gy"]])
        col = (0, 255, 255) if g["kind"] == "clean" else (0, 165, 255)
        for s in (-1, 1):   # each open finger: THICK x WIDTH rectangle outside +-OPEN/2
            u0, u1 = s * OPEN_MM / 2, s * (OPEN_MM / 2 + THICK_MM)
            corners = np.array([c + u0 * d - WIDTH_MM / 2 * nn, c + u1 * d - WIDTH_MM / 2 * nn,
                                c + u1 * d + WIDTH_MM / 2 * nn, c + u0 * d + WIDTH_MM / 2 * nn])
            cv2.fillPoly(top, [np.round(corners).astype(np.int32)], col)
            cv2.fillPoly(img, [np.round(to_px(corners + [a0, b0])).astype(np.int32)], col)
        line = np.array([c - OPEN_MM / 2 * d, c + OPEN_MM / 2 * d])
        cv2.line(top, *[tuple(np.round(q).astype(int)) for q in line], col, 1)
        lp = np.round(to_px(line + [a0, b0])).astype(int)
        cv2.line(img, tuple(lp[0]), tuple(lp[1]), col, 1)
        cp = to_px(np.array([c + [a0, b0]]))[0]
        cv2.circle(img, tuple(np.round(cp).astype(int)), 3, col, -1)
        txt = f"#{p['k']} {g['kind']} clamp {g['clamp_mm']}mm metal {int(g['metal_share'] * 100)}%"
        cv2.putText(img, txt, (int(cp[0]) + 40, int(cp[1])), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 3)
        cv2.putText(img, txt, (int(cp[0]) + 40, int(cp[1])), cv2.FONT_HERSHEY_SIMPLEX, 0.45, col, 1)


if __name__ == "__main__":
    if sys.argv[1] == "capture":
        capture(Path(sys.argv[2]))
    elif sys.argv[1] == "record":   # record [EVERY_S]: into grip_runs/recordings/<time>/ until SIGINT/SIGTERM
        import datetime
        out = Path(__file__).resolve().parent / "grip_runs" / "recordings" / datetime.datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        print(f"recording into {out}", flush=True)
        record(out, float(sys.argv[2]) if len(sys.argv) > 2 else 0.5)
    elif sys.argv[1] == "outlines":   # outlines PATH...: before/after SAM outlines into grip_runs/outlines/
        print("\n".join(compare_outlines(sys.argv[2:], Path(__file__).resolve().parent / "grip_runs" / "outlines")))
    elif sys.argv[1] == "compare":   # compare REF REF ...: references at different belt positions
        print("\n".join(compare([Path(p) for p in sys.argv[2:]])))
    elif sys.argv[1] == "reference":   # reference [COUNT EVERY_S]: into grip_runs/belt_refs/<time>
        import datetime
        out = REFS / datetime.datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        if len(sys.argv) > 3:
            reference(out, int(sys.argv[2]), float(sys.argv[3]))
        else:
            reference(out)
    else:   # plan DIR [DIR ...]: one model load for all
        import live
        predict, outline = live.load_rfdetr(sam=False)[0], load_outliner()
        for d in sys.argv[2:]:
            print("==", Path(d).name)
            print("\n".join(plan(Path(d), predict, outline)))
