"""Record the belt camera's MJPEG frames as-is (no re-encoding) with their timestamps.

usage: .venv/bin/python detection_eval/record.py recordings/NAME 2048 1536 300
Writes OUT_DIR/000000.jpg ... and OUT_DIR/frames.csv (index, unix time).
Manual focus 20 (the focus the camera calibration was made at), autofocus off.
Stop live.py first: only one program can hold the camera. Ctrl-C ends it early (frames so far are kept).
About 2.3 MB/s at 2048x1536, 15 fps.
"""
import sys
import time
from pathlib import Path

import cv2

out, width, height, seconds = Path(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]), float(sys.argv[4])
out.mkdir(parents=True, exist_ok=False)
cap = cv2.VideoCapture(0, cv2.CAP_V4L2)
cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
cap.set(cv2.CAP_PROP_FPS, 30)
cap.set(cv2.CAP_PROP_AUTOFOCUS, 0)
cap.set(cv2.CAP_PROP_FOCUS, 20)
cap.set(cv2.CAP_PROP_CONVERT_RGB, 0)  # hand back the camera's JPEG bytes
print(f"camera {cap.get(cv2.CAP_PROP_FRAME_WIDTH):.0f}x{cap.get(cv2.CAP_PROP_FRAME_HEIGHT):.0f}, "
      f"autofocus {cap.get(cv2.CAP_PROP_AUTOFOCUS):.0f}, focus {cap.get(cv2.CAP_PROP_FOCUS):.0f}", flush=True)
for _ in range(10):  # let exposure settle
    cap.read()
start = time.time()
n = 0
with open(out / "frames.csv", "w") as log:
    log.write("index,time\n")
    while time.time() - start < seconds:
        ok, buf = cap.read()
        if not ok:
            print("read failed", flush=True)
            break
        t = time.time()
        (out / f"{n:06d}.jpg").write_bytes(buf.tobytes())
        log.write(f"{n},{t:.4f}\n")
        n += 1
        if n % 150 == 0:
            print(f"{n} frames, {n / (t - start):.1f} fps", flush=True)
print(f"done: {n} frames in {time.time() - start:.1f} s", flush=True)
