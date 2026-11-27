"""Runs a Roboflow RF-DETR model over a recorded video, frame by frame, and saves the annotated copy.

usage: .venv/bin/python detect_video.py recordings/video_<time>.mp4 --weights models/<name>/weights.pth [--threshold 0.4]
Writes recordings/det_<model name>_<video name>.mp4 at the source's frame rate (every frame is detected,
so it takes ~180 ms per 2048x1536 frame on this Jetson), boxes drawn like detect_record.py, and prints
how many frames had detections. Doesn't need the camera, so it can run alongside the other programs.
"""
import argparse
import subprocess
import time
from pathlib import Path

import cv2
import numpy as np

from focus_web import OUT_DIR


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("video", type=Path)
    ap.add_argument("--weights", type=Path, required=True)
    ap.add_argument("--threshold", type=float, default=0.4)
    a = ap.parse_args()

    from rfdetr import RFDETRSmall  # slow import (torch)
    names = [n for n in (a.weights.parent / "class_names.txt").read_text().split("\n")
             if n and not n.startswith("background_class")]
    model = RFDETRSmall(pretrain_weights=str(a.weights), num_classes=len(names))

    cap = cv2.VideoCapture(str(a.video))
    fps, total = cap.get(cv2.CAP_PROP_FPS), int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    out = (OUT_DIR / f"det_{a.weights.parent.name}_{a.video.stem}").with_suffix(".mp4")
    # same JPEG -> H.264 pipeline as focus_web.Camera._convert, fed on stdin: a temporary .mjpeg of every
    # frame would be ~1 GB, more than the disk has free
    enc = subprocess.Popen(["gst-launch-1.0", "-q", "fdsrc", "fd=0", "!", "jpegparse", "!",
                            "capssetter", f"caps=image/jpeg,framerate={round(fps * 1000)}/1000", "!", "jpegdec", "!",
                            "videoconvert", "!", "video/x-raw,format=I420", "!",
                            "x264enc", "speed-preset=veryfast", "pass=qual", "quantizer=20", "!",
                            "video/x-h264,profile=high", "!", "h264parse", "!", "mp4mux", "!",
                            "filesink", f"location={out}"], stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    frames, hit, boxes, confs, t0 = 0, 0, 0, [], time.time()
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        det = model.predict(frame[:, :, ::-1].copy(), threshold=a.threshold)  # model wants RGB
        for (x1, y1, x2, y2), conf in zip(det.xyxy.astype(int), det.confidence):
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 4)
            cv2.putText(frame, f"{conf:.2f}", (x1, max(y1 - 10, 30)), cv2.FONT_HERSHEY_SIMPLEX, 1.4, (0, 255, 0), 3)
        enc.stdin.write(cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 85])[1].tobytes())
        frames += 1
        hit += len(det) > 0
        boxes += len(det)
        confs += list(det.confidence)
        if frames % 100 == 0:
            print(f"{frames}/{total} frames, {(time.time() - t0) / frames * 1000:.0f} ms each", flush=True)
    cap.release()
    enc.stdin.close()
    err = enc.stderr.read().decode().strip()
    print(f"saved {out}" if enc.wait() == 0 else f"mp4 encoding failed: {err[-200:]}")
    mean = f", mean confidence {np.mean(confs):.2f}" if confs else ""
    print(f"{frames} frames at {fps:.1f} fps: {hit} with detections ({hit / max(frames, 1):.0%}), "
          f"{boxes} boxes{mean}, {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
