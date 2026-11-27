"""RF-DETR + SAM2 + grip.choose over a recording: annotated crops and index.json for grip_review.py.

  .venv/bin/python grip_eval.py <video> <first frame> <last frame> <step>

Writes grip_runs/<video name>/ (not committed). Uses the GPU: stop live.py first on the Jetson.
Each crop shows the SAM outline (green; grey = cut by the image edge, which the tracker ignores), the
two open fingertips where grip.choose puts them (magenta = thin grip, orange = wide) and the grip centre.
"""
import json
import math
import sys
import time
from pathlib import Path

import cv2
import numpy as np

import belt_tracker  # noqa: E402
import grip  # noqa: E402
import gripper_spec as gs  # noqa: E402
import live  # noqa: E402

video = sys.argv[1]
out = Path(__file__).resolve().parent / "grip_runs" / Path(video).stem
first, last, step = (int(v) for v in sys.argv[2:5])
out.mkdir(parents=True, exist_ok=True)
live.load_settings()
predict, _ = live.load_rfdetr()
scale = 3.2
vx0, vy0, vx1, vy1 = live._status["crop"]
x0, y0, x1, y1 = (int(round(v * scale)) for v in (vx0, vy0, vx1, vy1))
cap = cv2.VideoCapture(video)
index = []
for f in range(first, last + 1, step):
    cap.set(cv2.CAP_PROP_POS_FRAMES, f)
    ok, frame = cap.read()
    if not ok:
        break
    sub = frame[y0:y1, x0:x1].copy()
    preds = predict(sub, 0.4)
    if not preds:
        continue
    img = sub.copy()
    objs = []
    outlines_mm = [belt_tracker._outline_mm(live.shift(q, x0, y0, scale)) for q in preds]
    for i, p in enumerate(preds):
        bx1, by1 = p["x"] - p["width"] / 2, p["y"] - p["height"] / 2
        bx2, by2 = p["x"] + p["width"] / 2, p["y"] + p["height"] / 2
        cut = by1 <= live.EDGE_PX * scale or by2 >= sub.shape[0] - live.EDGE_PX * scale
        info = {"conf": round(p["confidence"], 2), "cut": bool(cut)}
        if p["polygon"] is None:
            info["result"] = "no outline"
            cv2.rectangle(img, (int(bx1), int(by1)), (int(bx2), int(by2)), (0, 0, 255), 3)
            objs.append(info)
            continue
        poly_px = p["polygon"]
        cv2.polylines(img, [np.int32(poly_px)], True, (80, 220, 80) if not cut else (150, 150, 150), 3)
        if cut:
            info["result"] = "cut by image edge (not tracked)"
            objs.append(info)
            continue
        poly_mm = belt_tracker.to_belt_mm(((poly_px + [x0, y0]) / scale).astype(np.float32))
        t = time.perf_counter()
        r = grip.choose(poly_mm, obstacles=[o for j, o in enumerate(outlines_mm) if j != i])
        info["ms"] = round((time.perf_counter() - t) * 1000)
        info["failed"] = r["failed"]
        g = r["grip"]
        if g is None:
            info["result"] = "no grip"
            cv2.putText(img, "NO GRIP", (int(bx1), max(40, int(by1) - 10)), 0, 1.6, (0, 0, 255), 4)
        else:
            info["result"] = "grip"
            info["grip"] = {k: round(v, 1) if isinstance(v, float) else v for k, v in g.items()}
            a = math.radians(g["angle_deg"])
            along, close = np.array([math.cos(a), math.sin(a)]), np.array([-math.sin(a), math.cos(a)])
            centre = np.array([g["x_mm"], g["y_mm"]])

            def px(points_mm):
                return (belt_tracker.to_pixels(np.float32(points_mm)) * scale - [x0, y0]).astype(np.float32)

            for s in (-1, 1):   # the two open fingertips
                mid = centre + s * (gs.OPEN_GAP_MM / 2 + gs.FINGER_THICK_MM / 2) * close
                hw, ht = gs.TOOL_WIDTH_MM / 2, gs.FINGER_THICK_MM / 2
                corners = [mid + sa * hw * along + sb * ht * close for sa, sb in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
                cv2.fillPoly(img, [np.int32(px(corners))], (255, 0, 255) if g["thin"] else (0, 165, 255))
            c = px([centre])[0]
            cv2.circle(img, (int(c[0]), int(c[1])), 9, (0, 255, 255), -1)
            label = f'{g["angle_deg"]:+.0f} deg  {g["width_mm"]:.0f} mm'
            cv2.putText(img, label, (int(bx1), max(40, int(by1) - 10)), 0, 1.4, (0, 0, 0), 7)
            cv2.putText(img, label, (int(bx1), max(40, int(by1) - 10)), 0, 1.4, (255, 255, 255), 3)
        objs.append(info)
    small = cv2.resize(img, (img.shape[1] // 3, img.shape[0] // 3), interpolation=cv2.INTER_AREA)
    name = f"{f:05d}.jpg"
    cv2.imwrite(str(out / name), small, [cv2.IMWRITE_JPEG_QUALITY, 80])
    index.append({"frame": f, "image": name, "objects": objs})
    print(f, [o["result"] for o in objs], flush=True)
(out / "index.json").write_text(json.dumps(index, indent=1))
