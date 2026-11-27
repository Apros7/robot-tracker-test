"""Live view of a segmentation model on the touchscreen (Orbbec Gemini 336L colour camera).

    DISPLAY=:0 .venv/bin/python seg_live.py [--weights models/<name>/weights.pth] [--threshold 0.24]

Fullscreen Tk window: the belt part of the colour image (columns from the newest empty-belt
reference's belt.png, padded by CROP_PAD_PX, like the frames the model was trained on), with each
detection's mask filled green, its outline and confidence, and the model's frames per second.
The model is RF-DETR Seg Nano from Roboflow (`segmentation-m6ocb-1-rfdetr-seg-nano-t1`, trained on
the cropped belt recordings, 312 x 312 stretched; Roboflow recommends confidence 0.24). It runs on
the newest frame only (frames in between are shown without new masks). Quit (top right) frees the
camera. Holds the camera: quit grip_cases.py / OrbbecViewer first. Colour only, no depth.
"""

import argparse
import threading
import time
import tkinter as tk
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageTk

ROOT = Path(__file__).resolve().parent
WEIGHTS = ROOT / "models" / "segmentation-m6ocb-1-rfdetr-seg-nano-t1" / "weights.pth"
RESOLUTION = 312     # the model's training input size (inference_config.json)
CROP_PAD_PX = 20     # columns shown beside the belt, as in the exported training frames (x 466-886)
SCREEN = (1080, 1920)


def belt_columns() -> tuple[int, int]:
    """Colour-image columns of the belt (+ CROP_PAD_PX) from the newest reference, else 466..886."""
    import grip3d
    ref = grip3d.latest_reference()
    if ref is None:
        return 466, 886
    belt = cv2.imread(str(ref / "belt.png"), cv2.IMREAD_GRAYSCALE) > 0
    cols = np.nonzero(belt.any(axis=0))[0]
    return max(0, int(cols[0]) - CROP_PAD_PX), min(belt.shape[1], int(cols[-1]) + CROP_PAD_PX + 1)


def open_colour():
    """Colour 1280x800 RGB at 30 fps from the Orbbec; -> pipeline."""
    import pyorbbecsdk as ob
    pipe = ob.Pipeline()
    cfg = ob.Config()
    cfg.enable_stream(pipe.get_stream_profile_list(ob.OBSensorType.COLOR_SENSOR).get_video_stream_profile(1280, 800, ob.OBFormat.RGB, 30))
    pipe.start(cfg)
    return pipe


def draw(img, det):
    """Masks (green, 40 %), outlines and confidences of supervision Detections on a BGR image."""
    if det is None or len(det) == 0:
        return img
    over = img.copy()
    for m in det.mask:
        over[m] = (0, 220, 0)
    out = cv2.addWeighted(over, 0.4, img, 0.6, 0)
    for m, conf in zip(det.mask, det.confidence):
        cs, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(out, cs, -1, (0, 255, 0), 2)
        if cs:
            x, y, _, _ = cv2.boundingRect(max(cs, key=cv2.contourArea))
            cv2.putText(out, f"{conf:.2f}", (x, max(14, y - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 3)
            cv2.putText(out, f"{conf:.2f}", (x, max(14, y - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
    return out


class App:
    def __init__(self, weights: Path, threshold: float):
        self.threshold = threshold
        self.x0, self.x1 = belt_columns()
        self.lock = threading.Lock()
        self.frame = None        # newest belt crop (BGR)
        self.det = None          # newest detections, and the crop they were made on
        self.det_frame = None
        self.fps = 0.0
        self.status_text = "loading the model ..."
        self.stop = threading.Event()
        self.root = tk.Tk()
        self.root.configure(bg="black")
        self.root.attributes("-fullscreen", True)
        top = tk.Frame(self.root, bg="black")
        top.pack(fill="x")
        self.status = tk.Label(top, fg="white", bg="black", font=("DejaVu Sans", 20), anchor="w")
        self.status.pack(side="left", padx=10, pady=8, fill="x", expand=True)
        tk.Button(top, text="Quit", font=("DejaVu Sans", 20), command=self.quit).pack(side="right", padx=10, pady=8)
        self.view = tk.Label(self.root, bg="black")
        self.view.pack()
        threading.Thread(target=self.camera_loop, daemon=True).start()
        threading.Thread(target=self.model_loop, args=(weights,), daemon=True).start()
        self.root.after(50, self.tick)

    def camera_loop(self):
        try:
            pipe = open_colour()
        except Exception as e:
            self.status_text = f"camera failed: {e} (quit grip_cases.py / OrbbecViewer)"
            return
        try:
            while not self.stop.is_set():
                fs = pipe.wait_for_frames(1000)
                c = fs and fs.get_color_frame()
                if not c:
                    continue
                rgb = np.asanyarray(c.get_data()).reshape(c.get_height(), c.get_width(), 3)
                with self.lock:
                    self.frame = cv2.cvtColor(rgb[:, self.x0:self.x1], cv2.COLOR_RGB2BGR)
        finally:
            pipe.stop()

    def model_loop(self, weights):
        from rfdetr import RFDETRSegNano
        names = [n for n in (weights.parent / "class_names.txt").read_text().split("\n")
                 if n and not n.startswith("background_class")]
        model = RFDETRSegNano(pretrain_weights=str(weights), num_classes=len(names), resolution=RESOLUTION)
        self.status_text = "model loaded"
        times = []
        while not self.stop.is_set():
            with self.lock:
                frame = None if self.frame is None else self.frame.copy()
            if frame is None:
                time.sleep(0.05)
                continue
            t = time.time()
            det = model.predict(frame[:, :, ::-1].copy(), threshold=self.threshold)
            times.append(time.time() - t)
            times = times[-20:]
            with self.lock:
                self.det, self.det_frame = det, frame
                self.fps = len(times) / sum(times)

    def tick(self):
        with self.lock:
            frame, det, fps = self.det_frame, self.det, self.fps
        if frame is not None:
            img = draw(frame, det)
            h = SCREEN[1] - 90
            w = int(img.shape[1] * h / img.shape[0])
            img = cv2.resize(img, (w, h), interpolation=cv2.INTER_LINEAR)
            self.photo = ImageTk.PhotoImage(Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB)))
            self.view.config(image=self.photo)
            n = 0 if det is None else len(det)
            self.status_text = f"{n} metal object(s), model {fps:.1f} fps, threshold {self.threshold}"
        self.status.config(text=self.status_text)
        self.root.after(50, self.tick)

    def quit(self):
        self.stop.set()
        self.root.after(300, self.root.destroy)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", type=Path, default=WEIGHTS)
    ap.add_argument("--threshold", type=float, default=0.24)
    a = ap.parse_args()
    App(a.weights, a.threshold).root.mainloop()
