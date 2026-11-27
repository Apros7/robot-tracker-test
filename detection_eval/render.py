"""Side-by-side video of the current detector and a fine-tuned one on a recording (VP9 WebM).

usage: render.py RECORDING RUN_NAME OUT.webm [first last]
Left: YOLOE-26l on the 640x480 camera mode (what live.py runs today). Right: the fine-tuned
model at full resolution. Each frame is shown by the fold model that did not train on the
objects in it (fold b for the first half, fold a for the second), so it is a held-out view.
Frames that mix both halves use fold a. Outline colour = class (knife red, fork green, spoon magenta).
"""
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
from ultralytics import YOLO, YOLOE

sys.path.insert(0, str(Path(__file__).resolve().parent))
import evaluate

COLORS = {"knife": (60, 60, 255), "fork": (60, 220, 60), "spoon": (255, 80, 255), "cutlery": (0, 200, 255)}
LIVE_PROMPTS = ["fork", "knife", "spoon", "cutlery"]
HEIGHT = 900  # output panel height in pixels
device = "cuda" if torch.cuda.is_available() else "cpu"


def draw(panel, result, scale_to_panel, title):
    names = result.names
    if result.masks is not None:
        for outline, box in zip(result.masks.xy, result.boxes):
            name = names[int(box.cls[0])]
            pts = np.int32(np.round(np.asarray(outline) * scale_to_panel))
            if len(pts) >= 3:
                cv2.polylines(panel, [pts], True, COLORS.get(name, (255, 255, 255)), 3, cv2.LINE_AA)
                x, y = pts[:, 0].min(), pts[:, 1].min()
                label = f"{name} {float(box.conf[0]):.2f}"
                cv2.putText(panel, label, (int(x), max(20, int(y) - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 4, cv2.LINE_AA)
                cv2.putText(panel, label, (int(x), max(20, int(y) - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.7, COLORS.get(name, (255, 255, 255)), 2, cv2.LINE_AA)
    cv2.rectangle(panel, (0, 0), (panel.shape[1], 34), (0, 0, 0), -1)
    cv2.putText(panel, title, (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (255, 255, 255), 1, cv2.LINE_AA)


def main():
    recording, run, out = Path(sys.argv[1]), sys.argv[2], sys.argv[3]
    gt = evaluate.load(recording)
    first_frame, last_frame = (int(sys.argv[4]), int(sys.argv[5])) if len(sys.argv) > 5 else (min(gt["frames"]) , max(gt["frames"]))
    split = json.loads((recording / "dataset" / "split.json").read_text())
    first = set(split["first"])
    runs = recording / "dataset" / "runs"
    tuned = {f: YOLO(str(runs / f"{run}_{f}" / "weights" / "last.pt")) for f in ("a", "b")}
    live = YOLOE(str(Path(__file__).resolve().parent.parent / "models" / "yoloe-26l-seg.pt"))
    live.set_classes(LIVE_PROMPTS, live.get_text_pe(LIVE_PROMPTS))
    writer = None
    for index in range(first_frame, last_frame + 1):
        path = recording / f"{index:06d}.jpg"
        if not path.exists():
            continue
        image = cv2.imread(str(path))
        if image is None:
            continue
        full = evaluate.crop_frame(image, 1.0)
        small = evaluate.crop_frame(image, 1 / 3.2)
        k = HEIGHT / full.shape[0]
        left = cv2.resize(full, None, fx=k, fy=k)
        right = left.copy()
        r_live = live.predict(small, conf=0.10, imgsz=640, agnostic_nms=True, verbose=False, device=device)[0]
        draw(left, r_live, HEIGHT / small.shape[0], "now: YOLOE-26l, 640x480 camera")
        fold = "b" if index in first else "a"
        r_tuned = tuned[fold].predict(full, conf=0.25, imgsz=1024, verbose=False, device=device)[0]
        draw(right, r_tuned, k, f"fine-tuned {run}, 2048x1536 (held out)")
        frame = np.hstack([left, np.zeros((HEIGHT, 8, 3), np.uint8), right])
        cv2.putText(frame, f"frame {index}", (8, HEIGHT - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
        if writer is None:
            writer = cv2.VideoWriter(out, cv2.VideoWriter_fourcc(*"VP90"), 15, (frame.shape[1], frame.shape[0]))
        writer.write(frame)
    writer.release()


if __name__ == "__main__":
    main()
