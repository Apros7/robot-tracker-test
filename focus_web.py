"""Browser page to pick focus points, lock the camera's focus on them and record .mp4 video.

usage: .venv/bin/python focus_web.py [--port 8772] [--size 2048x1536] [--device 0]
Open http://<jetson ip>:8772 on the local network.
- Click the image to add focus points (click a point's chip to remove it). Each point gets a 1:1 loupe.
- "Find best focus" sweeps the lens (coarse, then fine) and measures sharpness (variance of the Laplacian)
  in a patch around every point. Each point's score is log(sharpness) scaled to 0..1 between its own
  worst and best focus; the chosen focus is the one whose worst point scores highest, i.e. the best
  compromise when points are at different distances. (Plain sharpness / peak is ~0 a little off the peak,
  so with two points at different depths it made the compromise noise; the log falls off gently.)
- The slider / buttons set focus by hand. Autofocus stays off; a watchdog re-locks the focus if the camera
  drifts (the UHD CAMERA keeps hunting unless autofocus is toggled on/off while streaming, see AGENTS.md).
- Record / Stop: the camera's JPEG frames are saved as-is while recording (no frames lost to encoding),
  Stop converts them to H.264 .mp4 in the background (gst-launch-1.0 ... x264enc ! mp4mux) at the measured
  frame rate. If the conversion fails the .mjpeg is kept.
Focus and points are saved to focus_web.json and restored on start. Stop live.py / record_web.py first:
only one program can hold the camera.
"""
import argparse
import fcntl
import json
import os
import struct
import subprocess
import threading
import time
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
OUT_DIR = HERE / "recordings"
STATE = HERE / "focus_web.json"
DEFAULT_FOCUS = 20  # same as live.CAMERA_FOCUS
PATCH = 0.04  # half size of the sharpness patch around a point, as a fraction of the image width
COARSE_STEPS = 24
SETTLE = 0.25  # s to let the lens move before measuring
WATCHDOG = 2.0  # s between focus checks

PAGE = r"""<!doctype html><html><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>Focus recorder</title>
<style>body{font-family:sans-serif;background:#111;color:#eee;margin:16px}
#wrap{position:relative;display:inline-block;max-width:100%;cursor:crosshair}
#cam{display:block;max-width:100%;border:1px solid #444}
.pt{position:absolute;border:2px solid;box-sizing:border-box;pointer-events:none}
.pt b{position:absolute;top:-1.4em;left:0;font-size:.9em}
button{font-size:1.05em;padding:.45em 1em;margin:.4em .4em 0 0}button:disabled{opacity:.4}
#rec{background:#c22;color:#fff}.row{margin-top:.6em}.chip{display:inline-block;margin:.2em;padding:.2em .6em;
border-radius:1em;color:#000;cursor:pointer}#loupes canvas{margin:.3em;border:2px solid}
input[type=range]{width:min(500px,90%)}#status{margin-top:.6em;white-space:pre-line}a{color:#8cf}</style></head><body>
<h3>Camera <small style="color:#999">(click the image to add focus points)</small></h3>
<div id="wrap"><img id="cam" src="/stream"><div id="marks"></div></div>
<div class="row" id="chips"></div><div id="loupes"></div>
<div class="row"><button id="auto" onclick="post('/autofocus')">Find best focus</button>
<button onclick="setPoints([])">Clear points</button></div>
<div class="row">Focus <b id="fval"></b> <span id="factual" style="color:#999"></span><br>
<button onclick="nudge(-10)">&laquo;</button><button onclick="nudge(-1)">&lsaquo;</button>
<input id="slider" type="range" onchange="post('/focus',{value:+this.value})">
<button onclick="nudge(1)">&rsaquo;</button><button onclick="nudge(10)">&raquo;</button></div>
<canvas id="chart" width="600" height="160" style="max-width:100%;display:none;margin-top:.6em"></canvas>
<div class="row"><button id="rec" onclick="post('/start')">Record</button><button onclick="post('/stop')">Stop</button></div>
<div id="status"></div><h3>Recordings</h3><ul id="files"></ul><script>
const COLORS=['#f5a623','#4fc3f7','#81c784','#f06292','#ba68c8','#fff176','#ff8a65','#a1887f'];
let S=null,dragging=false;const cam=document.getElementById('cam');
async function post(p,body){const r=await fetch(p,{method:'POST',body:body?JSON.stringify(body):''});
S=await r.json();render()}
function setPoints(pts){post('/points',{points:pts})}
function nudge(d){post('/focus',{value:S.focus+d*S.range[2]})}
document.getElementById('wrap').onclick=e=>{const r=cam.getBoundingClientRect();
setPoints([...S.points,[(e.clientX-r.left)/r.width,(e.clientY-r.top)/r.height]])};
const slider=document.getElementById('slider');slider.onpointerdown=()=>dragging=true;slider.onpointerup=()=>dragging=false;
function render(){if(!S)return;const s=S,col=i=>COLORS[i%COLORS.length];
if(!dragging){slider.min=s.range[0];slider.max=s.range[1];slider.step=s.range[2];slider.value=s.focus}
document.getElementById('fval').textContent=s.focus;
document.getElementById('factual').textContent=`(camera reports ${s.actual}, range ${s.range[0]}..${s.range[1]})`;
const w=2*s.patch*100,h=w*s.aspect;
document.getElementById('marks').innerHTML=s.points.map((p,i)=>`<div class="pt" style="border-color:${col(i)};color:${col(i)};
left:${p[0]*100-w/2}%;top:${p[1]*100-h/2}%;width:${w}%;height:${h}%"><b>${i+1}</b></div>`).join('');
const sc=s.sweep.result&&s.sweep.result.scores;
document.getElementById('chips').innerHTML=s.points.map((p,i)=>`<span class="chip" style="background:${col(i)}"
onclick="setPoints(S.points.filter((_,j)=>j!=${i}))">${i+1}${sc&&sc[i]!=null?` ${Math.round(sc[i]*100)}%`:''} &times;</span>`).join('');
const busy=s.sweep.running||s.recording;document.getElementById('auto').disabled=busy||!s.points.length;
document.getElementById('status').textContent=(s.recording?`Recording ${s.seconds.toFixed(0)} s, ${s.frames} frames`:
'Not recording')+` (camera ${s.fps.toFixed(1)} fps)`+(s.sweep.running?`\nFinding focus... ${Math.round(s.sweep.progress*100)}%`:'')+
(s.sweep.message?`\n${s.sweep.message}`:'')+(s.converting.length?`\nConverting to mp4: ${s.converting.join(', ')}`:'')+(s.last?`\n${s.last}`:'');
document.getElementById('files').innerHTML=s.files.map(f=>
`<li><a href="/recordings/${f.name}" download>${f.name}</a> (${f.mb.toFixed(0)} MB)</li>`).join('');
drawChart(s,col);syncLoupes(s,col)}
function drawChart(s,col){const c=document.getElementById('chart'),r=s.sweep.result;
if(!r||!r.curves.length){c.style.display='none';return}c.style.display='block';const g=c.getContext('2d');
g.clearRect(0,0,c.width,c.height);const [lo,hi]=[s.range[0],s.range[1]],X=v=>10+(v-lo)/(hi-lo||1)*(c.width-20),Y=v=>c.height-15-v*(c.height-30);
g.strokeStyle='#666';g.beginPath();g.moveTo(X(r.best),5);g.lineTo(X(r.best),c.height-10);g.stroke();
g.fillStyle='#999';g.font='11px sans-serif';g.fillText(`best ${r.best}`,X(r.best)+4,12);
r.curves.forEach((cv,i)=>{g.strokeStyle=col(i);g.lineWidth=2;g.beginPath();
r.focus.forEach((f,k)=>k?g.lineTo(X(f),Y(cv[k])):g.moveTo(X(f),Y(cv[k])));g.stroke()})}
let loupeKey='';function syncLoupes(s,col){const key=JSON.stringify(s.points);if(key==loupeKey)return;loupeKey=key;
document.getElementById('loupes').innerHTML=s.points.map((p,i)=>`<canvas width="200" height="200" style="border-color:${col(i)}"></canvas>`).join('')}
setInterval(()=>{if(!S||!cam.naturalWidth)return;document.querySelectorAll('#loupes canvas').forEach((c,i)=>{const p=S.points[i];if(!p)return;
try{c.getContext('2d').drawImage(cam,p[0]*cam.naturalWidth-100,p[1]*cam.naturalHeight-100,200,200,0,0,200,200)}catch(e){}})},250);
async function poll(){S=await (await fetch('/status')).json();render()}setInterval(poll,700);poll()</script></body></html>""".encode()


def focus_range(device: int) -> tuple[int, int, int]:
    """(min, max, step) of V4L2 'Focus, Absolute' via VIDIOC_QUERYCTRL (no v4l2-ctl on this machine)."""
    try:
        fd = os.open(f"/dev/video{device}", os.O_RDWR | os.O_NONBLOCK)
    except OSError:
        return 0, 255, 1
    try:
        buf = bytearray(struct.pack("I", 0x009A090A) + bytes(64))  # V4L2_CID_FOCUS_ABSOLUTE, sizeof v4l2_queryctrl = 68
        fcntl.ioctl(fd, 0xC0445624, buf)  # VIDIOC_QUERYCTRL
        lo, hi, step = struct.unpack_from("iii", buf, 40)
        return lo, hi, max(step, 1)
    except OSError:
        return 0, 255, 1
    finally:
        os.close(fd)


def sharpness(img: np.ndarray, point: tuple[float, float]) -> float:
    h, w = img.shape[:2]
    r = max(int(PATCH * w), 8)
    x, y = int(point[0] * w), int(point[1] * h)
    patch = img[max(y - r, 0):y + r, max(x - r, 0):x + r]
    return float(cv2.Laplacian(patch, cv2.CV_64F).var()) if patch.size else 0.0


class Camera:
    """Reads JPEG frames in a thread; keeps the latest for the page and appends to the recording.
    All cap.read/cap.set calls hold cap_lock (VideoCapture isn't thread safe)."""

    def __init__(self, device: int, size: tuple[int, int]):
        self.cap = cv2.VideoCapture(device, cv2.CAP_V4L2)
        self.cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, size[0])
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, size[1])
        self.cap.set(cv2.CAP_PROP_FPS, 30)
        self.cap.set(cv2.CAP_PROP_CONVERT_RGB, 0)  # hand back the camera's JPEG bytes
        if not self.cap.isOpened():
            raise SystemExit(f"cannot open camera {device} (is it plugged in? is live.py/record_web.py running?)")
        self.size = (int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
        self.range = focus_range(device)
        state = json.loads(STATE.read_text()) if STATE.exists() else {}
        self.points = [tuple(p) for p in state.get("points", [])]
        self.focus = self._clamp(state.get("focus", DEFAULT_FOCUS))
        self.cap_lock = threading.Lock()
        with self.cap_lock:
            self._lock_focus()
        self.actual = int(self.cap.get(cv2.CAP_PROP_FOCUS))
        print(f"camera {self.size[0]}x{self.size[1]}, focus range {self.range}, focus {self.actual}", flush=True)
        self.jpeg, self.seq = b"", 0
        self.cond = threading.Condition()
        self.lock = threading.Lock()
        self.fps = 0.0
        self.file = None
        self.path = None
        self.frames = 0
        self.started = 0.0
        self.last = ""
        self.converting: list[str] = []
        self.sweep = {"running": False, "progress": 0.0, "message": "", "result": None}
        self.running = True
        self.threads = [threading.Thread(target=self._loop, daemon=True),
                        threading.Thread(target=self._watchdog, daemon=True)]
        for t in self.threads:
            t.start()

    def close(self):
        """Finish a recording (waiting for its mp4), stop the threads and release the camera."""
        self.stop(wait=True)
        self.running = False
        for t in self.threads:
            t.join(timeout=WATCHDOG + 1)
        self.cap.release()

    def _clamp(self, v) -> int:
        lo, hi, step = self.range
        return int(min(max(lo + round((int(v) - lo) / step) * step, lo), hi))

    def _lock_focus(self):
        """Autofocus off only sticks if switched on and off while streaming (see live.lock_focus). Hold cap_lock."""
        for _ in range(3):
            self.cap.read()
        self.cap.set(cv2.CAP_PROP_AUTOFOCUS, 1)
        time.sleep(0.3)
        self.cap.read()
        self.cap.set(cv2.CAP_PROP_AUTOFOCUS, 0)
        time.sleep(0.3)
        self.cap.read()
        self.cap.set(cv2.CAP_PROP_FOCUS, self.focus)

    def _save(self):
        STATE.write_text(json.dumps({"focus": self.focus, "points": self.points}))

    def _loop(self):
        t_prev = time.time()
        while self.running:
            with self.cap_lock:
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
                self.seq += 1
                self.cond.notify_all()

    def _watchdog(self):
        """Keep the lens where we put it: if the camera reports another focus, lock it again."""
        while self.running:
            time.sleep(WATCHDOG)
            if self.sweep["running"] or not self.running:
                continue
            with self.cap_lock:
                self.actual = int(self.cap.get(cv2.CAP_PROP_FOCUS))
                if abs(self.actual - self.focus) > self.range[2]:
                    print(f"focus drifted to {self.actual}, re-locking at {self.focus}", flush=True)
                    self._lock_focus()
                    self.actual = int(self.cap.get(cv2.CAP_PROP_FOCUS))

    def _fresh_frame(self, n: int = 2) -> np.ndarray | None:
        """Grayscale image of the n-th frame from now (the first may have been exposed before the lens moved)."""
        with self.cond:
            target = self.seq + n
            if not self.cond.wait_for(lambda: self.seq >= target, timeout=3):
                return None
            jpeg = self.jpeg
        return cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_GRAYSCALE)

    def set_focus(self, value) -> None:
        self.focus = self._clamp(value)
        with self.cap_lock:
            self.cap.set(cv2.CAP_PROP_FOCUS, self.focus)
            self.actual = int(self.cap.get(cv2.CAP_PROP_FOCUS))
        self._save()

    def set_points(self, points) -> None:
        self.points = [(min(max(float(x), 0.0), 1.0), min(max(float(y), 0.0), 1.0)) for x, y in points][:8]
        self.sweep["result"] = None
        self._save()

    def autofocus(self) -> None:
        if self.sweep["running"] or self.file or not self.points:
            return
        self.sweep.update(running=True, progress=0.0, message="", result=None)
        threading.Thread(target=self._sweep, daemon=True).start()

    def _measure(self, values: list[int], done: int, total: int, out: dict[int, list[float]]) -> int:
        for v in values:
            if v in out:
                continue
            with self.cap_lock:
                self.cap.set(cv2.CAP_PROP_FOCUS, v)
            time.sleep(SETTLE)
            img = self._fresh_frame()
            if img is not None:
                out[v] = [sharpness(img, p) for p in self.points]
            done += 1
            self.sweep["progress"] = done / total
        return done

    def _sweep(self):
        lo, hi, step = self.range
        old = self.focus
        try:
            coarse = sorted({self._clamp(lo + (hi - lo) * i / (COARSE_STEPS - 1)) for i in range(COARSE_STEPS)})
            gap = max((hi - lo) // (COARSE_STEPS - 1), step)
            fine_step = max(step, gap // 6)
            total = len(coarse) + 2 * (gap // fine_step) + 1
            data: dict[int, list[float]] = {}
            # Coarse sweep from the near end; the motor moves less if we go back in one direction afterwards.
            done = self._measure(coarse, 0, total, data)
            best = self._pick(data)
            fine = [self._clamp(v) for v in range(best - gap, best + gap + 1, fine_step)]
            self._measure(fine, done, total, data)
            best = self._pick(data)
            self.set_focus(best)
            with self.cap_lock:  # one full re-lock so the camera can't start hunting again
                self._lock_focus()
            focus = sorted(data)
            curves = self._scores(data).T
            scores = [float(c[focus.index(best)]) for c in curves]
            self.sweep["result"] = {"best": best, "focus": focus, "curves": curves.round(3).tolist(), "scores": scores}
            self.sweep["message"] = (f"Best focus {best}. Score per point (100% = sharpest that point gets): "
                                     + ", ".join(f"{i + 1}: {s:.0%}" for i, s in enumerate(scores)))
            print(self.sweep["message"], flush=True)
        except Exception as e:  # don't leave the lens somewhere random
            self.set_focus(old)
            self.sweep["message"] = f"focus sweep failed: {e}"
        finally:
            self.sweep.update(running=False, progress=1.0)

    @staticmethod
    def _scores(data: dict[int, list[float]]) -> np.ndarray:
        """(focus values sorted, points) array: log sharpness scaled to 0..1 per point over the sweep."""
        m = np.log(np.array([data[f] for f in sorted(data)]) + 1.0)
        lo, hi = m.min(axis=0), m.max(axis=0)
        return (m - lo) / np.maximum(hi - lo, 1e-9)

    @classmethod
    def _pick(cls, data: dict[int, list[float]]) -> int:
        """Focus whose worst point scores highest; ties go to the higher mean."""
        focus, s = sorted(data), cls._scores(data)
        return focus[max(range(len(focus)), key=lambda i: (round(s[i].min(), 3), s[i].mean()))]

    def start(self):
        if self.sweep["running"]:
            return
        with self.lock:
            if self.file:
                return
            OUT_DIR.mkdir(exist_ok=True)
            self.path = OUT_DIR / f"video_{datetime.now():%Y-%m-%d_%H-%M-%S}"
            self.file = open(self.path.with_suffix(".mjpeg"), "wb")
            self.frames, self.started = 0, time.time()
        print(f"recording to {self.path}.mp4 (focus {self.focus})", flush=True)

    def stop(self, wait: bool = False):
        with self.lock:
            if not self.file:
                return
            self.file.close()
            self.file = None
            seconds, frames, path = time.time() - self.started, self.frames, self.path
        t = threading.Thread(target=self._convert, args=(path, frames, seconds))
        t.start()
        if wait:
            t.join()

    def _convert(self, path: Path, frames: int, seconds: float):
        raw, mp4 = path.with_suffix(".mjpeg"), path.with_suffix(".mp4")
        self.converting.append(mp4.name)
        ms = max(round(seconds * 1000), 1)
        # framerate caps must come after jpegparse (see AGENTS.md); I420 so every browser/player can play it
        r = subprocess.run(["gst-launch-1.0", "-q", "filesrc", f"location={raw}", "!", "jpegparse", "!",
                            "capssetter", f"caps=image/jpeg,framerate={frames * 1000}/{ms}", "!", "jpegdec", "!",
                            "videoconvert", "!", "video/x-raw,format=I420", "!",
                            "x264enc", "speed-preset=veryfast", "pass=qual", "quantizer=20", "!",
                            "video/x-h264,profile=high", "!", "h264parse", "!", "mp4mux", "!",
                            "filesink", f"location={mp4}"], capture_output=True, text=True)
        if r.returncode == 0 and mp4.exists() and mp4.stat().st_size > 0:
            raw.unlink()
            self.last = f"Saved {mp4.name} ({frames} frames, {seconds:.1f} s, {frames / max(seconds, 1e-3):.1f} fps)"
        else:  # keep the raw stream so nothing is lost
            mp4.unlink(missing_ok=True)
            self.last = f"{raw} kept (mp4 conversion failed: {r.stderr.strip()[-200:]})"
        self.converting.remove(mp4.name)
        print(self.last, flush=True)

    def status(self) -> dict:
        rec = self.file is not None
        busy = set(self.converting)
        return {"recording": rec, "frames": self.frames, "seconds": time.time() - self.started if rec else 0,
                "fps": self.fps, "last": self.last, "converting": self.converting, "focus": self.focus,
                "actual": self.actual, "range": self.range, "points": self.points, "patch": PATCH,
                "aspect": self.size[0] / self.size[1], "sweep": self.sweep,
                "files": [{"name": f.name, "mb": f.stat().st_size / 1e6}
                          for f in sorted(OUT_DIR.glob("video_*.mp4"), reverse=True) if f.name not in busy]}


def handler(cam: Camera):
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
                if not (f.name.startswith("video_") and f.suffix == ".mp4" and f.is_file()
                        and f.name not in cam.converting):
                    return self.send_error(404)
                self.send_response(200)
                self.send_header("Content-Type", "video/mp4")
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
            n = int(self.headers.get("Content-Length") or 0)
            body = json.loads(self.rfile.read(n) or b"{}")
            if self.path == "/start":
                cam.start()
            elif self.path == "/stop":
                cam.stop()
            elif self.path == "/points":
                cam.set_points(body.get("points", []))
            elif self.path == "/focus":
                if not cam.sweep["running"]:
                    cam.set_focus(body["value"])
            elif self.path == "/autofocus":
                cam.autofocus()
            else:
                return self.send_error(404)
            self._send(json.dumps(cam.status()).encode(), "application/json")

    return H


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8772)
    ap.add_argument("--device", type=int, default=0)
    ap.add_argument("--size", default="2048x1536")
    a = ap.parse_args()
    cam = Camera(a.device, tuple(int(v) for v in a.size.split("x")))
    server = ThreadingHTTPServer(("0.0.0.0", a.port), handler(cam))
    print(f"open http://<this device's ip>:{a.port}", flush=True)
    try:
        server.serve_forever()
    finally:
        cam.close()


if __name__ == "__main__":
    main()
