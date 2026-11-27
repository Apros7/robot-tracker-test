"""
Belt calibration for live.py from AprilTags lying flat on the belt, after tag_calib.py collected the
hand-held lens views (tag_calib/samples.json).

1. One camera frame (raw camera pixels, not turned) with >= 3 tags (tag36h11, 80 mm) flat on the belt,
   spread along it. Stop live.py and tag_calib.py first: only one program can hold the camera.
2. Joint least-squares fit: lens (rational model, k1..k6 p1 p2, or --dist 5) + a free pose per hand
   view + one plane with every belt tag on it (x, y, angle per tag). The hand views alone left the belt
   tags 3 px off a plane (they put the ends of the belt ~10 mm further away); with the plane they fit
   to 0.8 px (2026-11-20). See AGENTS.md for why the camera height still disagrees with the tape.
3. The lens is turned 180 degrees (live.CAMERA_ROTATE), an output matrix is chosen that keeps the
   belt's whole raw height in view, and the frame is undistorted.
4. Belt edges: per row the outermost blue pixels (sheets cover the edge in places, so only the
   outermost quarter is kept), projected onto the plane, RANSAC lines. x runs down the turned image
   (travel), y = 0 at the left edge, x = 0 at full-res row TOP_ROW.
5. settings.json gets "lens" (scaled to the 640-wide view, with "new_matrix"), "calibration" (4 belt
   corners in undistorted view pixels -> belt mm), "crop" (the belt) and pick_zero_px None. The old
   file is copied to settings.before_tag_belt_<time>.json. tag_calib/belt_fit.json keeps the fit.

Run:  .venv/bin/python tag_belt.py [--source 0] [--dist 8|5]    (8: ~8 min on the Jetson, 5: ~40 s)
      --image raw.png --settings copy.json to try it on a saved frame without touching settings.json.
"""
import argparse
import json
import shutil
import time

import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.sparse import lil_matrix

import tag_calib

SIZE = tag_calib.SIZE
W, H = SIZE
VIEW_W = 640
TOP_ROW, BOTTOM_ROW = 130, 1170       # full-res rows (turned, undistorted) of the belt's x range
OBJ = np.array([[0, 0, 0], [80, 0, 0], [80, 80, 0], [0, 80, 0]], float) * (tag_calib.TAG_MM / 80)
SQ = OBJ[:, :2] - tag_calib.TAG_MM / 2


def grab(source):
    cap = cv2.VideoCapture(source, cv2.CAP_V4L2)
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, W)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, H)
    for _ in range(15):
        ok, frame = cap.read()
    cap.release()
    if not ok:
        raise SystemExit("camera gave no frame (is live.py or tag_calib.py running?)")
    return frame


def detect(frame):
    grey = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    det = cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36h11),
                                  cv2.aruco.DetectorParameters())
    corners, ids, _ = det.detectMarkers(grey)
    crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.01)
    if ids is None:
        return []
    return [cv2.cornerSubPix(grey, c.reshape(-1, 1, 2), (5, 5), (-1, -1), crit).reshape(4, 2).astype(float)
            for c in corners]


def joint_fit(hand, belt, ndist):
    """Lens K, D (8 values, unused ones 0), plane rotation R and origin t (camera frame, mm), RMS px."""
    lens = json.load(open(f"{tag_calib.OUT}/lens.json"))
    k0, d0 = np.array(lens["camera_matrix"]), np.array(lens["dist"])
    ni = 4 + ndist
    x0 = [k0[0, 0], k0[1, 1], k0[0, 2], k0[1, 2]] + list(d0[:ndist])
    for c in hand:
        ok, r, t = cv2.solvePnP(OBJ, c, k0, d0, flags=cv2.SOLVEPNP_IPPE)
        x0 += list(r.ravel()) + list(t.ravel())
    cens = []
    for c in belt:
        ok, r, t = cv2.solvePnP(OBJ, c, k0, d0, flags=cv2.SOLVEPNP_IPPE)
        rot, _ = cv2.Rodrigues(r)
        cens.append((rot @ (OBJ[0] + [40, 40, 0]) + t.ravel(), np.arctan2(rot[1, 0], rot[0, 0])))
    origin = np.mean([c for c, _ in cens], axis=0)
    x0 += [0, 0, 0] + list(origin)
    for c, a in cens:
        x0 += [c[0] - origin[0], c[1] - origin[1], a]
    x0 = np.array(x0, float)
    nh, pb = len(hand), ni + 6 * len(hand)

    def kd(p):
        d = np.zeros(8)
        d[:ndist] = p[4:ni]
        return np.array([[p[0], 0, p[2]], [0, p[1], p[3]], [0, 0, 1]]), d

    def resid(p):
        k, d = kd(p)
        out = []
        for i, c in enumerate(hand):
            q = p[ni + 6 * i:ni + 6 * i + 6]
            pr, _ = cv2.projectPoints(OBJ, q[:3], q[3:], k, d)
            out.append((pr.reshape(-1, 2) - c).ravel())
        for j, c in enumerate(belt):
            x, y, a = p[pb + 6 + 3 * j:pb + 9 + 3 * j]
            ca, sa = np.cos(a), np.sin(a)
            pts = np.c_[SQ @ [[ca, sa], [-sa, ca]] + [x, y], np.zeros(4)]
            pr, _ = cv2.projectPoints(pts, p[pb:pb + 3], p[pb + 3:pb + 6], k, d)
            out.append((pr.reshape(-1, 2) - c).ravel())
        return np.concatenate(out)

    sparsity = lil_matrix((8 * nh + 8 * len(belt), len(x0)), dtype=int)
    sparsity[:, :ni] = 1
    for i in range(nh):
        sparsity[8 * i:8 * i + 8, ni + 6 * i:ni + 6 * i + 6] = 1
    for j in range(len(belt)):
        r0 = 8 * nh + 8 * j
        sparsity[r0:r0 + 8, pb:pb + 6] = 1
        sparsity[r0:r0 + 8, pb + 6 + 3 * j:pb + 9 + 3 * j] = 1
    fit = least_squares(resid, x0, jac_sparsity=sparsity, x_scale="jac")
    err = np.linalg.norm(fit.fun.reshape(-1, 2), axis=1)
    k, d = kd(fit.x)
    rot, _ = cv2.Rodrigues(fit.x[pb:pb + 3])
    return k, d, rot, fit.x[pb + 3:pb + 6], float(np.sqrt((err[:4 * nh] ** 2).mean())), float(np.sqrt((err[4 * nh:] ** 2).mean()))


def ransac_line(p, tol=1.5, seed=0):
    rng = np.random.default_rng(seed)
    best = None
    for _ in range(500):
        a, b = p[rng.choice(len(p), 2, replace=False)]
        dvec = (b - a) / (np.linalg.norm(b - a) + 1e-9)
        inl = np.abs((p - a) @ np.array([-dvec[1], dvec[0]])) < tol
        if best is None or inl.sum() > best.sum():
            best = inl
    q = p[best]
    m = q.mean(0)
    _, _, vt = np.linalg.svd(q - m)
    return m, vt[0], float(np.abs((q - m) @ vt[1]).max())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", type=int, default=0)
    ap.add_argument("--dist", type=int, choices=(5, 8), default=8)
    ap.add_argument("--image", help="raw (not turned) camera frame to use instead of the camera")
    ap.add_argument("--settings", default="settings.json", help="settings file to update")
    a = ap.parse_args()
    raw = cv2.imread(a.image) if a.image else grab(a.source)
    belt = detect(raw)
    print(f"{len(belt)} tags on the belt", flush=True)
    if len(belt) < 3:
        raise SystemExit("need at least 3 tags flat on the belt, spread along it")
    hand = [np.array(s, float) for s in json.load(open(f"{tag_calib.OUT}/samples.json"))["samples"]]
    t0 = time.time()
    k, d, rot, t, hand_rms, belt_rms = joint_fit(hand, belt, a.dist)
    print(f"fit {time.time() - t0:.0f} s: hand views {hand_rms:.2f} px, belt tags on one plane {belt_rms:.2f} px", flush=True)
    # turn 180 degrees: (X, Y, Z) -> (-X, -Y, Z), pixel (u, v) -> (W-1-u, H-1-v); p1, p2 change sign
    flip = np.diag([-1.0, -1.0, 1.0])
    kr = k.copy()
    kr[0, 2], kr[1, 2] = W - 1 - k[0, 2], H - 1 - k[1, 2]
    dr = d.copy()
    dr[2:4] *= -1
    rp, tp = flip @ rot, flip @ t
    n = rp[:, 2]
    dist_plane = float(n @ tp)
    probe = np.array([[[W / 2, 0]], [[W / 2, H - 1]], [[W / 2 - 300, 0]], [[W / 2 + 300, H - 1]]], np.float64)
    f_new = (H / 2 - 2) / np.abs(cv2.undistortPoints(probe, kr, dr).reshape(-1, 2)[:, 1]).max()
    new = np.array([[f_new, 0, W / 2], [0, f_new, H / 2], [0, 0, 1]])
    m1, m2 = cv2.initUndistortRectifyMap(kr, dr, None, new, SIZE, cv2.CV_16SC2)
    und = cv2.remap(cv2.rotate(raw, cv2.ROTATE_180), m1, m2, cv2.INTER_LINEAR)

    def to_plane(px):
        r = np.c_[(np.atleast_2d(px) - new[:2, 2]) / f_new, np.ones(len(np.atleast_2d(px)))]
        return ((r * (dist_plane / (r @ n))[:, None]) - tp) @ rp[:, :2]

    hsv = cv2.cvtColor(und, cv2.COLOR_BGR2HSV)
    blue = ((hsv[..., 0] > 95) & (hsv[..., 0] < 130) & (hsv[..., 1] > 90) & (hsv[..., 2] > 60)).astype(np.uint8)
    blue = cv2.morphologyEx(blue, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    left, right = [], []
    for v in range(40, H - 40, 2):
        xs = np.flatnonzero(blue[v, W // 4:3 * W // 4]) + W // 4
        if len(xs) >= 20:
            left.append((xs[0], v))
            right.append((xs[-1] + 1, v))
    left, right = np.array(left, float), np.array(right, float)
    left = left[left[:, 0] <= np.quantile(left[:, 0], 0.25) + 25]
    right = right[right[:, 0] >= np.quantile(right[:, 0], 0.75) - 25]
    ml, dl, sl = ransac_line(to_plane(left))
    mr, dr_, sr = ransac_line(to_plane(right))
    if dl @ dr_ < 0:
        dr_ = -dr_
    along = (dl + dr_) / np.linalg.norm(dl + dr_)
    across = np.array([-along[1], along[0]])
    pa, pb = to_plane(np.array([[W / 2, 300.0], [W / 2, 900.0]]))
    if (pb - pa) @ along < 0:
        along = -along
    if (mr - ml) @ across < 0:
        across = -across
    width = float((mr - ml) @ across)
    parallel = float(np.degrees(np.arccos(min(1.0, abs(dl @ dr_)))))
    print(f"belt width {width:.1f} mm (ruler 221), edges parallel within {parallel:.2f} deg, "
          f"straight within {sl:.1f} / {sr:.1f} mm; camera {abs(dist_plane):.0f} mm from the belt plane")

    def to_belt(px):
        p = to_plane(px)
        return np.c_[(p - ml) @ along, (p - ml) @ across]

    def from_belt(xy):
        p = ml + np.outer(xy[:, 0], along) + np.outer(xy[:, 1], across)
        x = tp + p @ rp[:, :2].T
        return x[:, :2] / x[:, 2:] * f_new + new[:2, 2]

    top, bottom = to_belt([[W / 2, TOP_ROW]])[0, 0], to_belt([[W / 2, BOTTOM_ROW]])[0, 0]
    corners = np.array([[top, 0], [bottom, 0], [bottom, width], [top, width]])
    s = W / VIEW_W
    to_view = np.array([[1 / s, 0, 0.5 / s - 0.5], [0, 1 / s, 0.5 / s - 0.5], [0, 0, 1]])
    pixel_pts = (from_belt(corners) + 0.5) / s - 0.5
    settings = json.load(open(a.settings))
    backup = a.settings.replace(".json", f".before_tag_belt_{time.strftime('%Y-%m-%d_%H-%M')}.json")
    shutil.copy(a.settings, backup)
    settings["lens"] = {"size": [VIEW_W, round(H / s)], "matrix": (to_view @ kr).tolist(), "dist": dr.tolist(),
                        "new_matrix": (to_view @ new).tolist(), "rms": round(belt_rms, 3), "views": len(hand),
                        "source": f"tag_belt.py {time.strftime('%Y-%m-%d %H:%M')}, turned 180"}
    settings["calibration"] = {"pixel_pts": np.round(pixel_pts, 2).tolist(),
                               "belt_mm": np.round(corners - [top, 0], 2).tolist()}
    settings["crop"] = [int(max(0, pixel_pts[:, 0].min() - 15)), 0,
                        int(min(VIEW_W, pixel_pts[:, 0].max() + 15)), round(H / s)]
    settings["pick_zero_px"] = None
    json.dump(settings, open(a.settings, "w"), indent=1)
    json.dump({"made": time.strftime("%Y-%m-%d %H:%M"), "K": k.tolist(), "D": d.tolist(), "plane_R": rot.tolist(),
               "plane_t": t.tolist(), "hand_rms_px": hand_rms, "belt_rms_px": belt_rms, "belt_width_mm": width,
               "camera_to_plane_mm": abs(dist_plane), "belt_tags": [c.tolist() for c in belt]},
              open(f"{tag_calib.OUT}/belt_fit.json", "w"), indent=1)
    print(f"{a.settings} written (old one in {backup}); belt x 0..{bottom - top:.0f} mm in view. "
          "Restart live.py, then set the zero point and redo the robot's pick line (robot_calibration.py).")


if __name__ == "__main__":
    main()
