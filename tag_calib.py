"""
Lens calibration from single AprilTags (tag36h11, printed `TAG_MM` = 80 mm black square), with a live
page on port 8778 (http://<jetson>:8778, reachable from a laptop) that shows where tags were already
collected, so the operator knows where to move the sheet next.

Each detected tag whose position or shape differs enough from the ones already kept is stored as one
view: its 4 corners (sub-pixel refined, full-res camera pixels) against the 80 mm square. Calibrate
fits cv2.calibrateCamera with the rational model (k1..k6, p1, p2) over all views and saves
tag_calib/lens.json (camera matrix, distortion, image size, RMS px). Samples go to
tag_calib/samples.json, so a restart keeps them.

Run:  .venv/bin/python tag_calib.py [--source 0]     (stop live.py first: only one can hold the camera)
"""
import argparse
import json
import os
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import cv2
import numpy as np

PORT = 8778
SIZE = (1920, 1200)          # camera mode (global shutter camera's largest)
TAG_MM = 80.0                # side of the black square
VIEW_W = 960                 # streamed image width
MIN_MOVE_PX = 40             # a new view needs its centre this far from a kept one ...
MIN_SHAPE = 0.08             # ... or this different a shape (normalised corner offsets)
MAX_SAMPLES = 600
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "tag_calib")
OBJ = np.array([[0, 0, 0], [TAG_MM, 0, 0], [TAG_MM, TAG_MM, 0], [0, TAG_MM, 0]], np.float32)


def shape_of(c):
    """Corners relative to their centre, divided by the mean radius: pose without position or size."""
    d = c - c.mean(0)
    return (d / np.linalg.norm(d, axis=1).mean()).ravel()


class State:
    def __init__(self):
        self.lock = threading.Lock()
        self.samples = []            # list of 4x2 float arrays
        self.jpeg = None
        self.lens = None             # dict once calibrated
        self.undistort = False
        self.msg = ""
        self.fps = 0.0
        self.live_ids = []
        self.live = []               # [(id, 4x2 corners px)] of the last frame
        os.makedirs(OUT, exist_ok=True)
        p = os.path.join(OUT, "samples.json")
        if os.path.exists(p):
            self.samples = [np.array(s, np.float32) for s in json.load(open(p))["samples"]]
        p = os.path.join(OUT, "lens.json")
        if os.path.exists(p):
            self.lens = json.load(open(p))

    def save_samples(self):
        with open(os.path.join(OUT, "samples.json"), "w") as f:
            json.dump({"size": SIZE, "tag_mm": TAG_MM, "samples": [s.tolist() for s in self.samples]}, f)

    def maybe_add(self, c):
        """Keep corners c (4x2 px) if no kept view is near it with a similar shape. True if kept."""
        if len(self.samples) >= MAX_SAMPLES:
            return False
        cen, sh = c.mean(0), shape_of(c)
        for s in self.samples:
            if np.linalg.norm(s.mean(0) - cen) < MIN_MOVE_PX and np.abs(shape_of(s) - sh).max() < MIN_SHAPE:
                return False
        self.samples.append(c)
        return True


def calibrate(st):
    with st.lock:
        samples = list(st.samples)
    if len(samples) < 20:
        return f"only {len(samples)} views, need at least 20"
    obj = [OBJ] * len(samples)
    img = [s.reshape(-1, 1, 2).astype(np.float32) for s in samples]
    k0 = np.array([[SIZE[0] / 2, 0, SIZE[0] / 2], [0, SIZE[0] / 2, SIZE[1] / 2], [0, 0, 1]], np.float64)
    flags = cv2.CALIB_RATIONAL_MODEL | cv2.CALIB_USE_INTRINSIC_GUESS
    rms, K, D, _, _ = cv2.calibrateCamera(obj, img, SIZE, k0, None, flags=flags)
    lens = {"model": "rational", "size": list(SIZE), "camera_matrix": K.tolist(),
            "dist": D.ravel().tolist(), "rms_px": rms, "views": len(samples), "tag_mm": TAG_MM,
            "made": time.strftime("%Y-%m-%d %H:%M")}
    with open(os.path.join(OUT, "lens.json"), "w") as f:
        json.dump(lens, f, indent=1)
    with st.lock:
        st.lens = lens
        st.undistort = True
    return f"calibrated: RMS {rms:.2f} px over {len(samples)} views"


def camera_loop(st, source):
    cap = cv2.VideoCapture(source, cv2.CAP_V4L2)
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, SIZE[0])
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, SIZE[1])
    det = cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36h11),
                                  cv2.aruco.DetectorParameters())
    crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.01)
    maps, t_last, n = None, time.time(), 0
    while True:
        ok, frame = cap.read()
        if not ok:
            st.msg = "camera read failed"
            time.sleep(0.5)
            continue
        grey = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        corners, ids, _ = det.detectMarkers(grey)
        live = []
        added = 0
        if ids is not None:
            for c, i in zip(corners, ids.ravel()):
                c = cv2.cornerSubPix(grey, c.reshape(-1, 1, 2), (5, 5), (-1, -1), crit).reshape(4, 2)
                live.append((int(i), c))
            with st.lock:
                for _, c in live:
                    added += st.maybe_add(c)
            if added:
                st.save_samples()
        with st.lock:
            samples, lens, und = list(st.samples), st.lens, st.undistort
        view = frame
        # coverage: every kept view as a filled, faint square
        cover = np.zeros(frame.shape[:2], np.uint8)
        for s in samples:
            cv2.fillConvexPoly(cover, s.astype(np.int32), 1)
        tint = np.zeros_like(frame)
        tint[cover > 0] = (0, 160, 0)
        view = cv2.addWeighted(view, 1.0, tint, 0.35, 0)
        for s in samples:
            cv2.polylines(view, [s.astype(np.int32)], True, (0, 200, 0), 1)
        for i, c in live:
            cv2.polylines(view, [c.astype(np.int32)], True, (0, 0, 255), 4)
            cv2.putText(view, str(i), tuple(c.mean(0).astype(int)), cv2.FONT_HERSHEY_SIMPLEX, 2, (0, 0, 255), 4)
        if und and lens:
            if maps is None or maps[0] != lens["made"]:
                K, D = np.array(lens["camera_matrix"]), np.array(lens["dist"])
                newK, _ = cv2.getOptimalNewCameraMatrix(K, D, SIZE, 1.0)
                m1, m2 = cv2.initUndistortRectifyMap(K, D, None, newK, SIZE, cv2.CV_16SC2)
                maps = (lens["made"], m1, m2)
            view = cv2.remap(frame, maps[1], maps[2], cv2.INTER_LINEAR)
        n += 1
        if time.time() - t_last >= 1:
            st.fps, n, t_last = n / (time.time() - t_last), 0, time.time()
        small = cv2.resize(view, (VIEW_W, VIEW_W * SIZE[1] // SIZE[0]), interpolation=cv2.INTER_AREA)
        ok, buf = cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, 75])
        with st.lock:
            st.jpeg, st.live_ids = buf.tobytes(), [i for i, _ in live]
            st.live = [(i, c.tolist()) for i, c in live]


PAGE = """<!doctype html><html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width">
<title>Tag calibration</title><style>
body{margin:0;font:16px system-ui;background:#111;color:#eee}img{width:100%;max-width:1400px;display:block}
.bar{padding:10px;display:flex;gap:10px;flex-wrap:wrap;align-items:center}
button{font:inherit;padding:8px 14px;border-radius:6px;border:0;background:#2a6;color:#fff;cursor:pointer}
button.alt{background:#555}#s{font-variant-numeric:tabular-nums}</style></head><body>
<div class="bar"><button onclick="post('/calibrate')">Calibrate</button>
<button class="alt" onclick="post('/toggle')">Raw / straightened</button>
<button class="alt" onclick="if(confirm('Delete all collected views?'))post('/clear')">Clear views</button>
<span id="s"></span></div><img src="/stream">
<div class="bar">Red = tags seen now. Green = places already collected. Move one sheet slowly over the whole image,
flat and tilted 20-40 degrees, until the green covers the corners and edges too.</div>
<script>
async function post(p){document.getElementById('s').textContent='...';
 const r=await fetch(p,{method:'POST'});document.getElementById('s').textContent=await r.text();}
setInterval(async()=>{try{const j=await(await fetch('/stats')).json();
 if(document.getElementById('s').textContent.startsWith('views')||!document.getElementById('s').textContent)
 document.getElementById('s').textContent=`views ${j.views} | tags now ${j.live.join(', ')||'-'} | ${j.fps.toFixed(1)} fps`+
 (j.rms!=null?` | lens RMS ${j.rms.toFixed(2)} px`:'')+(j.msg?' | '+j.msg:'');}catch(e){}},500);
</script></body></html>"""


def make_handler(st):
    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def _send(self, body, ctype="text/plain; charset=utf-8"):
            body = body.encode() if isinstance(body, str) else body
            self.send_response(200)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Access-Control-Allow-Origin", "*")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path == "/":
                self._send(PAGE, "text/html; charset=utf-8")
            elif self.path == "/stats":
                with st.lock:
                    d = {"ready": st.jpeg is not None, "views": len(st.samples), "live": st.live_ids,
                         "fps": st.fps, "rms": st.lens["rms_px"] if st.lens else None, "msg": st.msg}
                self._send(json.dumps(d), "application/json")
            elif self.path == "/tags":
                with st.lock:
                    d = {"size": SIZE, "tags": [{"id": i, "corners": c} for i, c in st.live]}
                self._send(json.dumps(d), "application/json")
            elif self.path.startswith("/stream"):
                self.send_response(200)
                self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=f")
                self.end_headers()
                last = None
                try:
                    while True:
                        with st.lock:
                            j = st.jpeg
                        if j is not None and j is not last:
                            self.wfile.write(b"--f\r\nContent-Type: image/jpeg\r\nContent-Length: %d\r\n\r\n" % len(j))
                            self.wfile.write(j + b"\r\n")
                            last = j
                        time.sleep(0.03)
                except (BrokenPipeError, ConnectionResetError):
                    pass
            else:
                self.send_error(404)

        def do_POST(self):
            if self.path == "/calibrate":
                try:
                    self._send(calibrate(st))
                except cv2.error as e:
                    self._send(f"calibration failed: {e}")
            elif self.path == "/toggle":
                with st.lock:
                    st.undistort = not st.undistort and st.lens is not None
                    u = st.undistort
                self._send("straightened" if u else "raw")
            elif self.path == "/clear":
                with st.lock:
                    st.samples = []
                st.save_samples()
                self._send("views cleared")
            else:
                self.send_error(404)
    return H


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", type=int, default=0)
    ap.add_argument("--port", type=int, default=PORT)
    a = ap.parse_args()
    st = State()
    threading.Thread(target=camera_loop, args=(st, a.source), daemon=True).start()
    print(f"tag calibration page on http://0.0.0.0:{a.port}", flush=True)
    ThreadingHTTPServer(("0.0.0.0", a.port), make_handler(st)).serve_forever()


if __name__ == "__main__":
    main()
