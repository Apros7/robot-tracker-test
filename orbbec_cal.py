"""Belt calibration for live.py from the Orbbec Gemini 336L's empty-belt reference (no tags, no clicks).

    .venv/bin/python orbbec_cal.py [REF] --mark-px X Y [--mark-above-mm H] [--pick-distance 664]
        [--downstream right|left] [--dark --top-row T --edge-rows LO HI] [--write]

REF is a grip_runs/belt_refs/<time>/ folder (default: the newest). It holds the belt plane (depth),
the colour camera's intrinsics and the empty belt's colour picture. Every belt pixel's ray is cut
with that plane, which gives camera mm; the belt's two blue edges, fitted as lines on the plane, give
the axes: y = 0 along the image's lower edge (robot Y 87, the edge with the larger robot Y),
+y up the image, +x along the belt to the image's right (downstream: the robot is off the right
side, 2026-11-26). The x origin is the image's left end of the belt; the pick line comes from the
mark: `pick_zero_px` = the mark (view pixels), `pick_distance_mm` = its distance to robot X 0.
`--downstream left` turns +x to the image's left (the belt runs right to left), x origin then at the
belt's right end; y = 0 stays the lower edge, +y up the image.

`--dark` is for a belt that isn't blue (the dark belt, 2026-12-01): REF is then a capture folder
with only depth_mm.npy, colour.png and camera.json (no ref.json/belt.png). The belt is the rows from
`--top-row` (the highest row that is still belt: the far edge may be outside the picture) down to the
lower edge, found per DARK_BLOCK_PX column block as the strongest bright-to-dark step in rows
`--edge-rows LO HI`. The plane is fitted to depth over the belt (grip3d.fit_plane). The axes come from
that one edge, so no width or parallel check is printed.

live.py maps view pixels (the colour frame at VIEW_WIDTH 640, i.e. half size, no lens undistortion)
with a homography: written as 4 corner points, fitted to the plane mapping over the belt, so the
lens's small distortion (k1 -0.03) shows only as the fit's residual, which is printed.
--write backs up settings.json to settings.<date>.bak.json and writes the new one (other keys, such as
record_crop, kept).
"""
import argparse
import hashlib
import json
import shutil
import time
from pathlib import Path

import cv2
import numpy as np

import grip3d

ROOT = Path(__file__).resolve().parent
VIEW_SCALE = 2.0      # live.py's view is the 1280-wide colour frame at 640
EDGE_MARGIN_PX = 40   # edge points this far inside the belt's left/right ends only
CROP_PAD_PX = 10      # detector crop: the belt's bounding box padded by this (view pixels)
DARK_BLOCK_PX = 40    # --dark: lower edge searched per column block this wide
DARK_INSET_PX = 30    # --dark: the plane is fitted this far inside the belt's rows (and 100 px from the sides)


def on_plane(R, n, p0, above=0.0):
    """Camera mm where rays R (..., 3) meet the plane n, p0 shifted `above` mm toward the camera."""
    d = float(p0 @ n) + above
    return R * (d / (R @ n))[..., None]


def edge_points(colour, belt):
    """Per column inside the belt: the top and bottom belt-blue pixel (rows), as two (N, 2) arrays of (col, row)."""
    blue = grip3d.blue_mask(colour) & (belt > 0)
    cols = np.nonzero(belt.any(0))[0]
    top, bottom = [], []
    for c in range(cols[0] + EDGE_MARGIN_PX, cols[-1] - EDGE_MARGIN_PX):
        rows = np.nonzero(blue[:, c])[0]
        if len(rows) > 50:
            top.append((c, rows[0]))
            bottom.append((c, rows[-1]))
    return np.array(top, float), np.array(bottom, float)


def dark_edge(colour, lo, hi):
    """--dark: the belt's lower edge as (N, 2) (col, row): per DARK_BLOCK_PX block of columns, the row of
    the strongest drop in brightness (column-block mean, 3-row smoothed) between rows lo and hi."""
    g = cv2.cvtColor(colour, cv2.COLOR_BGR2GRAY).astype(np.float32)
    pts = []
    for c0 in range(0, g.shape[1] - DARK_BLOCK_PX + 1, DARK_BLOCK_PX):
        s = np.convolve(g[lo:hi, c0:c0 + DARK_BLOCK_PX].mean(1), np.ones(3) / 3, "same")
        d = np.diff(s)[2:-2]
        pts.append((c0 + DARK_BLOCK_PX / 2, lo + 2 + int(np.argmin(d)) + 0.5))
    return np.array(pts)


def dark_reference(ref: Path, top_row: int, lo: int, hi: int):
    """--dark: (info, cam, colour, belt mask, lower-edge points) from a capture folder."""
    depth = np.load(ref / "depth_mm.npy")
    cam = json.loads((ref / "camera.json").read_text())
    colour = cv2.imread(str(ref / "colour.png"))
    bottom = dark_edge(colour, lo, hi)
    # Blocks that took a mark on the belt's rim or a stain instead of the edge are off the line (2026-12-01:
    # 9 of 32, up to 17 px; a least-squares fit with a 3-sigma cut kept some and tilted the edge 0.4 deg),
    # so the line is a median of pairwise slopes (Theil-Sen) and points more than 3 px off it are dropped.
    i, j = np.triu_indices(len(bottom), 1)
    a = float(np.median((bottom[j, 1] - bottom[i, 1]) / (bottom[j, 0] - bottom[i, 0])))
    b = float(np.median(bottom[:, 1] - a * bottom[:, 0]))
    bottom = bottom[np.abs(bottom[:, 1] - (a * bottom[:, 0] + b)) <= 3.0]
    a, b = np.polyfit(bottom[:, 0], bottom[:, 1], 1)
    rows = np.arange(depth.shape[0])[:, None]
    cols = np.arange(depth.shape[1])[None, :]
    belt = ((rows >= top_row) & (rows <= a * cols + b)).astype(np.uint8)
    R, _ = grip3d.rays(cam, depth.shape)
    sel = (rows >= top_row + DARK_INSET_PX) & (rows <= a * cols + b - DARK_INSET_PX) & (cols >= 100) \
        & (cols < depth.shape[1] - 100) & (depth > 0)
    n, p0, sd = grip3d.fit_plane(R * depth[..., None], sel)
    info = {"n": n.tolist(), "p0": p0.tolist(), "distance_mm": round(float(abs(p0 @ n)), 1), "plane_sd_mm": round(sd, 2)}
    return info, cam, colour, belt, bottom


def fit_line(P):
    """3D line through points P (N, 3) after 3 rounds of dropping points 3 robust sigmas off. -> (point, unit direction, rms mm)."""
    keep = np.ones(len(P), bool)
    for _ in range(3):
        c = P[keep].mean(0)
        d = np.linalg.svd(P[keep] - c, full_matrices=False)[2][0]
        off = P - c - np.outer((P - c) @ d, d)
        r = np.linalg.norm(off, axis=1)
        keep = r < max(3 * 1.4826 * np.median(r[keep]), 0.5)
    return c, d, float(np.sqrt((r[keep] ** 2).mean()))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("ref", nargs="?", help="belt reference folder (default: newest)")
    ap.add_argument("--mark-px", nargs=2, type=float, required=True, help="the mark in full colour pixels (1280x800)")
    ap.add_argument("--mark-above-mm", type=float, default=0.0, help="the mark's height above the belt (a sheet's thickness)")
    ap.add_argument("--pick-distance", type=float, default=664.0, help="mm along the belt from the mark to robot X 0")
    ap.add_argument("--downstream", choices=("right", "left"), default="right",
                    help="the image side the belt runs to (+x); the robot is off that side")
    ap.add_argument("--dark", action="store_true", help="belt not blue: REF is a capture folder, edge from brightness")
    ap.add_argument("--top-row", type=int, default=0, help="--dark: highest colour row that is still belt")
    ap.add_argument("--edge-rows", nargs=2, type=int, help="--dark: colour rows to search for the lower edge")
    ap.add_argument("--write", action="store_true")
    a = ap.parse_args()
    ref = Path(a.ref) if a.ref else grip3d.latest_reference()
    if a.dark:
        if not a.edge_rows:
            ap.error("--dark needs --edge-rows LO HI")
        info, cam, colour, belt, bottom = dark_reference(ref, a.top_row, *a.edge_rows)
        top = None
    else:
        info = json.loads((ref / "ref.json").read_text())
        cam = json.loads((ref / "camera.json").read_text())
        colour = cv2.imread(str(ref / "colour.png"))
        belt = cv2.imread(str(ref / "belt.png"), cv2.IMREAD_GRAYSCALE)
        top, bottom = edge_points(colour, belt)
    n, p0 = np.array(info["n"]), np.array(info["p0"])
    R, _ = grip3d.rays(cam, belt.shape)

    P_bot = on_plane(R[bottom[:, 1].astype(int), bottom[:, 0].astype(int)], n, p0)
    cb, db, rms_b = fit_line(P_bot)
    # +x to the image's right: the direction in which the column grows along the bottom edge
    right = on_plane(R[int(bottom[-1, 1]), int(bottom[-1, 0])], n, p0) - on_plane(R[int(bottom[0, 1]), int(bottom[0, 0])], n, p0)
    if db @ right < 0:
        db = -db
    if top is not None:
        P_top = on_plane(R[top[:, 1].astype(int), top[:, 0].astype(int)], n, p0)
        ct, dt, rms_t = fit_line(P_top)
        if dt @ db < 0:
            dt = -dt
        u = (db + dt) / np.linalg.norm(db + dt)
    else:
        u = db
    if a.downstream == "left":
        u = -u
    u = u - (u @ n) * n
    u /= np.linalg.norm(u)
    v = np.cross(n, u)
    up = on_plane(R[0, belt.shape[1] // 2], n, p0) - on_plane(R[belt.shape[0] - 1, belt.shape[1] // 2], n, p0)
    if up @ v < 0:   # +y up the image, from the lower edge toward the far one
        v = -v
    if top is not None:
        width = float((ct - cb) @ v)
        parallel_deg = float(np.degrees(np.arccos(min(1.0, abs(dt @ db)))))

    def to_belt(P, origin):
        return np.stack([(P - origin) @ u, (P - origin) @ v], -1)

    # x origin: the belt's upstream end in the image (its first belt column on that side, on the bottom edge)
    cols = np.nonzero(belt.any(0))[0]
    end = (bottom[0, 1], cols[0]) if a.downstream == "right" else (bottom[-1, 1], cols[-1])
    left = on_plane(R[int(end[0]), int(end[1])], n, p0)
    origin = cb + ((left - cb) @ u) * u
    # Homography from view pixels over the belt to belt mm
    ys, xs = np.nonzero(belt[::8, ::8])
    ys, xs = ys * 8, xs * 8
    mm = to_belt(on_plane(R[ys, xs], n, p0), origin)
    view = np.stack([xs, ys], -1) / VIEW_SCALE
    H, _ = cv2.findHomography(view.astype(np.float32), mm.astype(np.float32))
    fit = cv2.perspectiveTransform(view.reshape(-1, 1, 2).astype(np.float32), H).reshape(-1, 2)
    err = np.linalg.norm(fit - mm, axis=1)
    x1, y1, w, h = cv2.boundingRect(cv2.findNonZero(belt))
    corners = np.float32([[x1, y1], [x1 + w, y1], [x1 + w, y1 + h], [x1, y1 + h]]) / VIEW_SCALE
    corners_mm = cv2.perspectiveTransform(corners.reshape(-1, 1, 2), H).reshape(-1, 2)
    mx, my = a.mark_px
    mark = to_belt(on_plane(R[int(round(my)), int(round(mx))], n, p0, a.mark_above_mm), origin)
    crop = [max(0, int(x1 / VIEW_SCALE) - CROP_PAD_PX), max(0, int(y1 / VIEW_SCALE) - CROP_PAD_PX),
            min(int(belt.shape[1] / VIEW_SCALE), int((x1 + w) / VIEW_SCALE) + CROP_PAD_PX),
            min(int(belt.shape[0] / VIEW_SCALE), int((y1 + h) / VIEW_SCALE) + CROP_PAD_PX)]
    calib = {"pixel_pts": [[round(float(x), 2), round(float(y), 2)] for x, y in corners],
             "belt_mm": [[round(float(x), 2), round(float(y), 2)] for x, y in corners_mm]}
    cal_id = hashlib.sha1(json.dumps({"calibration": calib, "lens": None}, sort_keys=True).encode()).hexdigest()[:10]
    print(f"reference {ref.name}: camera {info['distance_mm']} mm above the belt")
    if top is not None:
        print(f"edges: width {width:.1f} mm, {parallel_deg:.2f} deg apart, line rms top {rms_t:.2f} / bottom {rms_b:.2f} mm")
    else:
        print(f"lower edge: {len(bottom)} points, line rms {rms_b:.2f} mm; plane sd {info['plane_sd_mm']} mm; "
              f"far belt row {a.top_row} at y {to_belt(on_plane(R[a.top_row, belt.shape[1] // 2], n, p0), origin)[1]:.1f} mm")
    print(f"homography vs plane: median {np.median(err):.2f} mm, p99 {np.percentile(err, 99):.2f}, max {err.max():.2f}")
    print(f"mark at belt x {mark[0]:.1f} mm, y {mark[1]:.1f} mm -> pick line (robot X 0) at x {mark[0] + a.pick_distance:.1f}")
    print(f"crop (view px) {crop}; camera_cal_id {cal_id}")
    settings = {"crop": crop, "manual_speed": None, "grid": True, "calibration": calib, "lens": None,
                "pick_distance_mm": a.pick_distance,
                "pick_zero_px": [round(mx / VIEW_SCALE, 1), round(my / VIEW_SCALE, 1)]}
    print(json.dumps(settings))
    if a.write:
        path = ROOT / "settings.json"
        if path.exists():   # keys this doesn't set (the screen's record_crop) are kept
            settings = {**json.loads(path.read_text()), **settings}
            backup = ROOT / f"settings.{time.strftime('%Y-%m-%d_%H-%M-%S')}.bak.json"
            shutil.copy(path, backup)
            print(f"backup {backup.name}")
        path.write_text(json.dumps(settings, indent=2))
        print("wrote settings.json")


if __name__ == "__main__":
    main()
