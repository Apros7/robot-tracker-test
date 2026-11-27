"""focus_web.py without a camera: a fake VideoCapture whose two textured halves are sharpest at focus 30 and 70."""
import json
import threading
import time
import unittest
import urllib.request
from http.server import ThreadingHTTPServer
from unittest import mock

import cv2
import numpy as np

import focus_web

SHARP_AT = (30, 70)  # left half, right half


class FakeCap:
    def __init__(self, *a):
        self.props = {cv2.CAP_PROP_FRAME_WIDTH: 640, cv2.CAP_PROP_FRAME_HEIGHT: 480, cv2.CAP_PROP_FOCUS: 0}
        rng = np.random.default_rng(0)
        self.texture = (rng.random((480, 640)) * 255).astype(np.uint8)

    def release(self):
        pass

    def isOpened(self):
        return True

    def set(self, prop, value):
        if prop not in (cv2.CAP_PROP_FRAME_WIDTH, cv2.CAP_PROP_FRAME_HEIGHT):
            self.props[prop] = value
        return True

    def get(self, prop):
        return self.props.get(prop, 0)

    def read(self):
        time.sleep(0.005)
        f = self.props[cv2.CAP_PROP_FOCUS]
        img = self.texture.copy()
        for i, sharp in enumerate(SHARP_AT):
            half = img[:, i * 320:(i + 1) * 320]
            sigma = abs(f - sharp) / 8
            if sigma > 0.05:
                half[:] = cv2.GaussianBlur(half, (0, 0), sigma)
        return True, cv2.imencode(".jpg", img)[1]


class FocusWebTest(unittest.TestCase):
    def setUp(self):
        self.tmp = __import__("tempfile").TemporaryDirectory()
        tmp = focus_web.Path(self.tmp.name)
        self.patches = [mock.patch.object(focus_web.cv2, "VideoCapture", FakeCap),
                        mock.patch.object(focus_web, "focus_range", lambda d: (0, 100, 1)),
                        mock.patch.object(focus_web, "SETTLE", 0), mock.patch.object(focus_web, "WATCHDOG", 0.05),
                        mock.patch.object(focus_web, "STATE", tmp / "state.json"),
                        mock.patch.object(focus_web, "OUT_DIR", tmp / "rec")]
        for p in self.patches:
            p.start()
        self.cam = focus_web.Camera(0, (640, 480))

    def tearDown(self):
        self.cam.close()
        for p in self.patches:
            p.stop()
        self.tmp.cleanup()

    def wait_sweep(self):
        t0 = time.time()
        while self.cam.sweep["running"] and time.time() - t0 < 60:
            time.sleep(0.05)
        self.assertFalse(self.cam.sweep["running"])

    def test_one_point_finds_its_peak(self):
        self.cam.set_points([(0.25, 0.5)])
        self.cam.autofocus()
        self.wait_sweep()
        self.assertLessEqual(abs(self.cam.focus - 30), 2, self.cam.sweep)

    def test_two_points_get_the_compromise(self):
        self.cam.set_points([(0.25, 0.5), (0.75, 0.5)])
        self.cam.autofocus()
        self.wait_sweep()
        self.assertLessEqual(abs(self.cam.focus - 50), 3, self.cam.sweep)
        self.assertEqual(len(self.cam.sweep["result"]["scores"]), 2)
        self.assertEqual(json.loads(focus_web.STATE.read_text())["focus"], self.cam.focus)

    def test_watchdog_relocks_drifted_focus(self):
        self.cam.set_focus(40)
        self.cam.cap.props[cv2.CAP_PROP_FOCUS] = 12  # camera hunted away
        time.sleep(1.5)
        self.assertEqual(self.cam.cap.props[cv2.CAP_PROP_FOCUS], 40)

    def test_http_and_mp4_recording(self):
        server = ThreadingHTTPServer(("127.0.0.1", 0), focus_web.handler(self.cam))
        threading.Thread(target=server.serve_forever, daemon=True).start()
        url = f"http://127.0.0.1:{server.server_address[1]}"

        def post(p, body=None):
            req = urllib.request.Request(url + p, data=json.dumps(body or {}).encode(), method="POST")
            return json.loads(urllib.request.urlopen(req).read())

        self.assertIn(b"Find best focus", urllib.request.urlopen(url + "/").read())
        self.assertEqual(post("/focus", {"value": 33.4})["focus"], 33)
        self.assertEqual(post("/points", {"points": [[0.1, 0.2]]})["points"], [[0.1, 0.2]])
        post("/start")
        time.sleep(1.0)
        self.cam.stop(wait=True)
        files = json.loads(urllib.request.urlopen(url + "/status").read())["files"]
        self.assertEqual(len(files), 1, self.cam.last)
        data = urllib.request.urlopen(url + "/recordings/" + files[0]["name"]).read()
        self.assertEqual(data[4:8], b"ftyp")
        server.shutdown()


if __name__ == "__main__":
    unittest.main()
