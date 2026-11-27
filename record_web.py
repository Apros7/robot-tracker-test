"""Browser page to check the camera and record video: live view, Record / Stop buttons.

usage: .venv/bin/python record_web.py [--port 8771] [--size 2048x1536] [--device 0]
Open http://<jetson ip>:8771 on the local network. The page lists the recordings with download links. Recordings go to recordings/video_YYYY-MM-DD_HH-MM-SS.avi.
The camera's MJPEG frames are saved as-is (no re-encoding): while recording they go to a .mjpeg file,
and Stop muxes that into an .avi at the measured frame rate with gst-launch-1.0 (avimux), then deletes it.
Stop live.py first: only one program can hold the camera.
"""
import argparse
import subprocess
import threading
import time
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import cv2

OUT_DIR = Path(__file__).resolve().parent / "recordings"
FOCUS = 20  # same as live.CAMERA_FOCUS

PAGE = b"""<!doctype html><html><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>Camera recorder</title>
<style>body{font-family:sans-serif;background:#111;color:#eee;margin:16px}
img{max-width:100%;border:1px solid #444}button{font-size:1.2em;padding:.5em 1.2em;margin:.5em .5em 0 0}
#rec{background:#c22;color:#fff}#status{margin-top:.6em}</style></head><body>
<h3>Camera</h3><img src="/stream"><div>
<button id="rec" onclick="post('/start')">Record</button><button onclick="post('/stop')">Stop</button></div>
<div id="status"></div><h3>Recordings</h3><ul id="files"></ul><script>
async function post(p){await fetch(p,{method:'POST'});poll()}
async function poll(){const s=await (await fetch('/status')).json();
document.getElementById('status').textContent=s.recording?
`Recording ${s.seconds.toFixed(0)} s, ${s.frames} frames`:(s.last?`Saved ${s.last}`:'Not recording')+` (camera ${s.fps.toFixed(1)} fps)`;
document.getElementById('files').innerHTML=s.files.map(f=>
`<li><a style="color:#8cf" href="/recordings/${f.name}" download>${f.name}</a> (${f.mb.toFixed(0)} MB)</li>`).join('')}
setInterval(poll,1000);poll()</script></body></html>"""


class Camera:
    """Reads JPEG frames in a thread; keeps the latest for the page and appends to the recording."""

    def __init__(self, device: int, size: tuple[int, int]):
        self.cap = cv2.VideoCapture(device, cv2.CAP_V4L2)
        self.cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, size[0])
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, size[1])
        self.cap.set(cv2.CAP_PROP_FPS, 30)
        self.cap.set(cv2.CAP_PROP_CONVERT_RGB, 0)  # hand back the camera's JPEG bytes
        if not self.cap.isOpened():
            raise SystemExit(f"cannot open camera {device}")
        # Autofocus off only sticks if switched on and off while streaming (see live.lock_focus).
        for _ in range(5):
            self.cap.read()
        self.cap.set(cv2.CAP_PROP_AUTOFOCUS, 1)
        time.sleep(0.3)
        self.cap.read()
        self.cap.set(cv2.CAP_PROP_AUTOFOCUS, 0)
        time.sleep(0.3)
        self.cap.read()
        self.cap.set(cv2.CAP_PROP_FOCUS, FOCUS)
        print(f"camera {self.cap.get(cv2.CAP_PROP_FRAME_WIDTH):.0f}x{self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT):.0f}, "
              f"focus {self.cap.get(cv2.CAP_PROP_FOCUS):.0f}", flush=True)
        self.jpeg = b""
        self.cond = threading.Condition()
        self.lock = threading.Lock()
        self.fps = 0.0
        self.file = None
        self.path = None
        self.frames = 0
        self.started = 0.0
        self.last = ""
        threading.Thread(target=self._loop, daemon=True).start()

    def _loop(self):
        t_prev = time.time()
        while True:
            ok, buf = self.cap.read()
            if not ok:
                time.sleep(0.05)
                continue
            jpeg = buf.tobytes()
            now = time.time()
            self.fps = 0.9 * self.fps + 0.1 / max(now - t_prev, 1e-3)
            t_prev = now
            with self.lock:
                if self.file:
                    self.file.write(jpeg)
                    self.frames += 1
            with self.cond:
                self.jpeg = jpeg
                self.cond.notify_all()

    def start(self):
        with self.lock:
            if self.file:
                return
            OUT_DIR.mkdir(exist_ok=True)
            self.path = OUT_DIR / f"video_{datetime.now():%Y-%m-%d_%H-%M-%S}"
            self.file = open(self.path.with_suffix(".mjpeg"), "wb")
            self.frames, self.started = 0, time.time()
        print(f"recording to {self.path}.avi", flush=True)

    def stop(self):
        with self.lock:
            if not self.file:
                return
            self.file.close()
            self.file = None
            seconds, frames, path = time.time() - self.started, self.frames, self.path
        fps = max(round(frames / max(seconds, 1e-3)), 1)
        raw, avi = path.with_suffix(".mjpeg"), path.with_suffix(".avi")
        r = subprocess.run(["gst-launch-1.0", "-q", "filesrc", f"location={raw}", "!", "jpegparse", "!",
                            "capssetter", f"caps=image/jpeg,framerate={fps}/1", "!", "avimux", "!",
                            "filesink", f"location={avi}"], capture_output=True, text=True)
        if r.returncode == 0 and avi.exists() and avi.stat().st_size > 0:
            raw.unlink()
            self.last = f"{avi} ({frames} frames, {seconds:.1f} s, {fps} fps)"
        else:  # keep the raw stream so nothing is lost
            self.last = f"{raw} (AVI mux failed: {r.stderr.strip()[-200:]})"
        print("saved", self.last, flush=True)

    def status(self) -> dict:
        rec = self.file is not None
        return {"recording": rec, "frames": self.frames, "seconds": time.time() - self.started if rec else 0,
                "fps": self.fps, "last": self.last,
                "files": [{"name": f.name, "mb": f.stat().st_size / 1e6}
                          for f in sorted(OUT_DIR.glob("video_*.avi"), reverse=True)]}


def handler(cam: Camera):
    import json

    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def _send(self, body: bytes, ctype: str):
            self.send_response(200)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path == "/":
                self._send(PAGE, "text/html")
            elif self.path == "/status":
                self._send(json.dumps(cam.status()).encode(), "application/json")
            elif self.path == "/stream":
                self.send_response(200)
                self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
                self.end_headers()
                try:
                    while True:
                        with cam.cond:
                            cam.cond.wait(timeout=1)
                            jpeg = cam.jpeg
                        if jpeg:
                            self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: "
                                             + str(len(jpeg)).encode() + b"\r\n\r\n" + jpeg + b"\r\n")
                except (BrokenPipeError, ConnectionResetError):
                    pass
            elif self.path.startswith("/recordings/"):
                f = OUT_DIR / Path(self.path).name  # name only: no paths outside recordings/
                if not (f.name.startswith("video_") and f.suffix == ".avi" and f.is_file()):
                    return self.send_error(404)
                self.send_response(200)
                self.send_header("Content-Type", "video/x-msvideo")
                self.send_header("Content-Length", str(f.stat().st_size))
                self.send_header("Content-Disposition", f'attachment; filename="{f.name}"')
                self.end_headers()
                try:
                    with open(f, "rb") as fh:
                        while chunk := fh.read(1 << 20):
                            self.wfile.write(chunk)
                except (BrokenPipeError, ConnectionResetError):
                    pass
            else:
                self.send_error(404)

        def do_POST(self):
            if self.path == "/start":
                cam.start()
            elif self.path == "/stop":
                cam.stop()
            else:
                return self.send_error(404)
            self._send(json.dumps(cam.status()).encode(), "application/json")

    return H


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8771)
    ap.add_argument("--device", type=int, default=0)
    ap.add_argument("--size", default="2048x1536")
    a = ap.parse_args()
    cam = Camera(a.device, tuple(int(v) for v in a.size.split("x")))
    server = ThreadingHTTPServer(("0.0.0.0", a.port), handler(cam))
    print(f"open http://<this device's ip>:{a.port}", flush=True)
    try:
        server.serve_forever()
    finally:
        cam.stop()


if __name__ == "__main__":
    main()
