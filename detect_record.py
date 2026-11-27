"""Browser page that runs the Roboflow RF-DETR model on the live camera and records what it sees.

usage: .venv/bin/python detect_record.py [--port 8773] [--threshold 0.4] [--weights models/<name>/weights.pth]
Open http://<jetson ip>:8773 on the local network. Stop focus_web.py / live.py / record_web.py first:
only one program can hold the camera.
- The camera, focus lock (focus from focus_web.json) and focus watchdog are focus_web.Camera.
- A detector thread takes the newest frame, runs RF-DETR on the GPU (~180 ms at 2048x1536 on this Jetson,
  so ~5 detections/s) and draws the boxes with their confidence; the page shows that annotated stream.
- Record / Stop saves two files in recordings/: det_<time>.mp4 (annotated frames, at the detector's rate)
  and video_<time>.mp4 (the raw camera at ~15 fps, via Camera.start/stop). Both are converted with
  Camera._convert after Stop, so they appear a little later.
Weights: download with the ROBOFLOW_API_KEY in .env from
https://api.roboflow.com/models/v1/external/weights?modelId=<model id> (the "torch" package: weights.pth,
class_names.txt); see AGENTS.md "Roboflow RF-DETR".
"""
import argparse
import json
import threading
import time
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import cv2
import numpy as np

from focus_web import OUT_DIR, Camera

HERE = Path(__file__).resolve().parent
WEIGHTS = HERE / "models" / "elongated-metal-object-trial-6-rfdetr-small-t1" / "weights.pth"

PAGE = r"""<!doctype html><html><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>Detection recorder</title>
<style>body{font-family:sans-serif;background:#111;color:#eee;margin:16px}
#cam{display:block;max-width:100%;border:1px solid #444}
button{font-size:1.05em;padding:.45em 1em;margin:.6em .4em 0 0}button:disabled{opacity:.4}
#rec{background:#c22;color:#fff}#status{margin-top:.6em;white-space:pre-line}a{color:#8cf}</style></head><body>
<h3>RF-DETR live <small id="model" style="color:#999"></small></h3>
<img id="cam" src="/stream">
<div><button id="rec" onclick="post('/start')">Record</button><button id="stop" onclick="post('/stop')">Stop</button></div>
<div id="status"></div><h4>Recordings</h4><div id="files"></div>
<script>
function post(p){fetch(p,{method:'POST'}).then(tick)}
function tick(){fetch('/status').then(r=>r.json()).then(s=>{
 document.getElementById('model').textContent=s.model+'  threshold '+s.threshold;
 document.getElementById('rec').disabled=s.recording;document.getElementById('stop').disabled=!s.recording;
 document.getElementById('status').textContent=(s.recording?'RECORDING '+s.seconds.toFixed(0)+' s, '+s.frames+' annotated frames\n':'')
  +'camera '+s.fps.toFixed(1)+' fps, detector '+s.det_fps.toFixed(1)+' /s ('+s.det_ms.toFixed(0)+' ms), '+s.boxes+' boxes, focus '+s.actual
  +(s.converting.length?'\nconverting: '+s.converting.join(', '):'')+(s.last?'\n'+s.last:'');
 document.getElementById('files').innerHTML=s.files.map(f=>'<a href="/recordings/'+f.name+'" download>'+f.name+'</a> '+f.mb.toFixed(1)+' MB').join('<br>');
})}
setInterval(tick,1000);tick();
</script></body></html>""".encode()


class Detector:
    """Runs the model on the camera's newest frame in a loop; keeps the newest annotated JPEG and,
    while recording, appends it to det_<time>.mjpeg."""

    def __init__(self, cam: Camera, weights: Path, threshold: float):
        from rfdetr import RFDETRSmall  # slow import (torch); keep it out of module import
        names = (weights.parent / "class_names.txt").read_text().split("\n")
        self.names = [n for n in names if n and not n.startswith("background_class")]
        self.model = RFDETRSmall(pretrain_weights=str(weights), num_classes=len(self.names))
        self.model.predict(np.zeros((cam.size[1], cam.size[0], 3), np.uint8), threshold=threshold)  # first call ~5 s
        self.cam, self.threshold, self.label = cam, threshold, weights.parent.name
        self.jpeg, self.seq, self.cond = b"", 0, threading.Condition()
        self.lock = threading.Lock()
        self.file, self.path, self.frames, self.started = None, None, 0, 0.0
        self.ms, self.rate, self.boxes = 0.0, 0.0, 0
        self.running = True
        self.thread = threading.Thread(target=self._loop, daemon=True)
        self.thread.start()

    def _loop(self):
        seen, t_prev = -1, time.time()
        while self.running:
            with self.cam.cond:
                self.cam.cond.wait_for(lambda: self.cam.seq != seen, timeout=1)
                seen, jpeg = self.cam.seq, self.cam.jpeg
            if not jpeg:
                continue
            frame = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
            t = time.time()
            det = self.model.predict(frame[:, :, ::-1].copy(), threshold=self.threshold)  # model wants RGB
            self.ms = 0.8 * self.ms + 0.2 * (time.time() - t) * 1000
            self.boxes = len(det)
            for (x1, y1, x2, y2), conf in zip(det.xyxy.astype(int), det.confidence):
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 4)
                cv2.putText(frame, f"{conf:.2f}", (x1, max(y1 - 10, 30)), cv2.FONT_HERSHEY_SIMPLEX, 1.4, (0, 255, 0), 3)
            out = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 85])[1].tobytes()
            now = time.time()
            self.rate = 0.8 * self.rate + 0.2 / max(now - t_prev, 1e-3)
            t_prev = now
            with self.lock:
                if self.file:
                    self.file.write(out)
                    self.frames += 1
            with self.cond:
                self.jpeg, self.seq = out, self.seq + 1
                self.cond.notify_all()

    def start(self):
        with self.lock:
            if self.file:
                return
            OUT_DIR.mkdir(exist_ok=True)
            self.path = OUT_DIR / f"det_{datetime.now():%Y-%m-%d_%H-%M-%S}"
            self.file = open(self.path.with_suffix(".mjpeg"), "wb")
            self.frames, self.started = 0, time.time()
        self.cam.start()
        print(f"recording to {self.path}.mp4 and the raw camera to video_*.mp4", flush=True)

    def stop(self, wait: bool = False):
        with self.lock:
            if not self.file:
                return
            self.file.close()
            self.file = None
            seconds, frames, path = time.time() - self.started, self.frames, self.path
        self.cam.stop()
        t = threading.Thread(target=self.cam._convert, args=(path, frames, seconds))  # same JPEG -> mp4 pipeline
        t.start()
        if wait:
            t.join()

    def status(self) -> dict:
        s = self.cam.status()
        rec = self.file is not None
        busy = set(s["converting"])
        s.update(recording=rec, frames=self.frames, seconds=time.time() - self.started if rec else 0,
                 model=self.label, threshold=self.threshold, det_ms=self.ms, det_fps=self.rate, boxes=self.boxes,
                 files=[{"name": f.name, "mb": f.stat().st_size / 1e6}
                        for f in sorted(list(OUT_DIR.glob("det_*.mp4")) + list(OUT_DIR.glob("video_*.mp4")),
                                        key=lambda f: f.stat().st_mtime, reverse=True) if f.name not in busy])
        return s


def handler(det: Detector):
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
                self._send(json.dumps(det.status()).encode(), "application/json")
            elif self.path == "/stream":
                self.send_response(200)
                self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
                self.end_headers()
                try:
                    while True:
                        with det.cond:
                            det.cond.wait(timeout=1)
                            jpeg = det.jpeg
                        if jpeg:
                            self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: "
                                             + str(len(jpeg)).encode() + b"\r\n\r\n" + jpeg + b"\r\n")
                except (BrokenPipeError, ConnectionResetError):
                    pass
            elif self.path.startswith("/recordings/"):
                f = OUT_DIR / Path(self.path).name  # name only: no paths outside recordings/
                if f.suffix == ".mp4" and f.name.startswith(("det_", "video_")) and f.is_file():
                    self.send_response(200)
                    self.send_header("Content-Type", "video/mp4")
                    self.send_header("Content-Length", str(f.stat().st_size))
                    self.send_header("Content-Disposition", f'attachment; filename="{f.name}"')
                    self.end_headers()
                    with open(f, "rb") as fh:
                        while chunk := fh.read(1 << 20):
                            self.wfile.write(chunk)
                else:
                    self.send_error(404)
            else:
                self.send_error(404)

        def do_POST(self):
            if self.path == "/start":
                det.start()
            elif self.path == "/stop":
                det.stop()
            else:
                return self.send_error(404)
            self._send(b"{}", "application/json")

    return H


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8773)
    ap.add_argument("--device", type=int, default=0)
    ap.add_argument("--size", default="2048x1536")
    ap.add_argument("--weights", type=Path, default=WEIGHTS)
    ap.add_argument("--threshold", type=float, default=0.4)
    ap.add_argument("--record", action="store_true", help="start recording right away")
    a = ap.parse_args()
    cam = Camera(a.device, tuple(int(v) for v in a.size.split("x")))
    print(f"loading {a.weights}", flush=True)
    det = Detector(cam, a.weights, a.threshold)
    if a.record:
        det.start()
    server = ThreadingHTTPServer(("0.0.0.0", a.port), handler(det))
    print(f"open http://<this device's ip>:{a.port}", flush=True)
    try:
        server.serve_forever()
    finally:
        det.stop(wait=True)
        cam.close()


if __name__ == "__main__":
    main()
