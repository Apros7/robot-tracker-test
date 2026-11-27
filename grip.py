"""Where to grip an object: a fixed checklist on its outline, not a search for the best spot.

The outline (belt mm) is rasterised at 1 mm per pixel. A candidate grip is a point on the metal plus
the direction the fingers close in (every ANGLE_STEP_DEG). It passes only if all of these hold
(gripper sizes from gripper_spec.py):

  1. fits:     everything between the open fingers' landing spots (and CLEARANCE_MM beyond them),
               over the fingers' width, is at most OPEN_GAP_MM - 2 * MARGIN_MM across.
  2. clear:    no metal under either open fingertip or within CLEARANCE_MM of it (follows from 1:
               the window checked reaches past the fingertips).
  3. through:  every line across the fingers' faces (1 mm apart, all but THROUGH_MM at each side of
               TOOL_WIDTH_MM) meets metal between them: the fingers close on a section, not a tip.
  4. even:     under the fingers that section has parallel sides (its width changes at most
               EVEN_MM) and runs straight (its middle moves at most EVEN_MM): no wedge, corner or
               bend that the fingers would squeeze out of; and nothing else between the fingers
               (the whole span is at most EVEN_MM wider than the section).
  5. others:   no other object (`obstacles`: the other detections' outlines) within OTHERS_MM of
               the open gripper's whole outline, so it doesn't come down on a stone next to the piece.

The grip centre is the middle of what lies between the fingers. Of the passing grips the thin ones
(at most THIN_MM across) come first, then the rest; within that, the one nearest the middle along
the object's length wins: equally far from both ends, measured along the metal (`along_middle`).
That gives the bottom of a U (the centre of mass can be nearer an arm), the middle of an S and of a
straight piece, and the handle end of a spoon. Distances are compared in MIDDLE_STEP_MM steps, and
within a step the narrower section wins (square on a strip beats a few mm nearer the middle at a tilt),
then the one nearest the middle. No passing grip ->
None, with how many candidates failed each check.

`angle_deg` is the gripped section's direction, from belt +x towards +y, in (-90, 90], like
belt_tracker.object_pose's: the fingers close across it, so belt_pick turns W to it unchanged.
"""

from __future__ import annotations

import math

import cv2
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra

import gripper_spec

ANGLE_STEP_DEG = 10       # closing directions tried: 0, 10, ... 170
STEP_MM = 2               # candidate points every this many mm on the metal
MARGIN_MM = 8.0           # what's gripped stays this far inside each open fingertip
CLEARANCE_MM = 3.0        # no metal within this of the outside of a fingertip
THROUGH_MM = 2            # 'through': metal across the finger width, all but this at each side
EVEN_MM = 3               # 'even': the section's width and middle vary at most this under the fingers
THIN_MM = 25.0            # grips at most this wide are preferred
MIDDLE_STEP_MM = 10.0     # distances from the middle along the length are compared in steps of this
OTHERS_MM = 5.0           # 'others': other objects stay this far outside the open gripper's outline


def rasterise(polygon_mm, pad: float) -> tuple[np.ndarray, np.ndarray]:
    """The filled outline at 1 mm per pixel (uint8 0/1, rows = y) and the belt mm of pixel (0, 0)."""
    pts = np.asarray(polygon_mm, np.float64).reshape(-1, 2)
    origin = np.floor(pts.min(axis=0) - pad)
    size = np.ceil(pts.max(axis=0) + pad - origin).astype(int) + 1
    mask = np.zeros((size[1], size[0]), np.uint8)
    cv2.fillPoly(mask, [np.round(pts - origin).astype(np.int32)], 1)
    return mask, origin


def along_middle(mask: np.ndarray) -> np.ndarray:
    """Per pixel of the mask, how far it is from the middle along the object's length, in mm:
    |dA - dB| / 2 with dA, dB the distances along the metal (8-connected) to the two ends A and B
    (A farthest from the centre of mass, B farthest from A). inf off the mask or where unreachable."""
    ys, xs = np.nonzero(mask)
    out = np.full(mask.shape, np.inf)
    if len(ys) == 0:
        return out
    index = np.full(mask.shape, -1, np.int64)
    index[ys, xs] = np.arange(len(ys))
    src, dst, cost = [], [], []
    height, width = mask.shape
    for dy, dx, w in ((0, 1, 1.0), (1, 0, 1.0), (1, 1, math.sqrt(2)), (1, -1, math.sqrt(2))):
        # a: each pixel, b: its neighbour at (+dy, +dx); dy is never negative.
        a = index[:height - dy, max(0, -dx):width - max(0, dx)]
        b = index[dy:, max(0, dx):width - max(0, -dx)]
        both = (a >= 0) & (b >= 0)
        src.append(a[both]); dst.append(b[both]); cost.append(np.full(both.sum(), w))
    n = len(ys)
    graph = coo_matrix((np.concatenate(cost), (np.concatenate(src), np.concatenate(dst))), shape=(n, n)).tocsr()
    cy, cx = ys.mean(), xs.mean()
    start = int(np.argmin((ys - cy) ** 2 + (xs - cx) ** 2))
    d0 = dijkstra(graph, directed=False, indices=start)
    a = int(np.argmax(np.where(np.isfinite(d0), d0, -1)))
    da = dijkstra(graph, directed=False, indices=a)
    b = int(np.argmax(np.where(np.isfinite(da), da, -1)))
    db = dijkstra(graph, directed=False, indices=b)
    out[ys, xs] = np.abs(da - db) / 2
    return out


def choose(polygon_mm, spec=gripper_spec, obstacles=()) -> dict:
    """The grip for an outline in belt mm, away from `obstacles` (other outlines in belt mm). Returns {"grip": None or {x_mm, y_mm, angle_deg, width_mm,
    thin, offset_mm}, "failed": {check: count}, "candidates": n}. offset_mm is how far the grip is
    from the middle along the object's length (along_middle)."""
    gap, thick, width = spec.OPEN_GAP_MM, spec.FINGER_THICK_MM, spec.TOOL_WIDTH_MM
    reach = int(math.ceil(gap / 2 + thick + CLEARANCE_MM))   # half window checked across the fingers
    half_w = int(round(width / 2))
    mask, origin = rasterise(polygon_mm, reach + half_w + OTHERS_MM + 4)
    others = np.zeros_like(mask)
    for obstacle in obstacles:
        pts = np.asarray(obstacle, np.float64).reshape(-1, 2)
        if len(pts) >= 3:
            cv2.fillPoly(others, [np.round(pts - origin).astype(np.int32)], 1)
    others[mask > 0] = 0   # an obstacle overlapping the piece itself: only what lies beside it counts
    m = cv2.moments(mask, binaryImage=True)
    failed = {"fits": 0, "through": 0, "even": 0, "others": 0}
    if m["m00"] < 1:
        return {"grip": None, "failed": failed, "candidates": 0}
    centre = np.array([m["m10"] / m["m00"], m["m01"] / m["m00"]])   # mask pixels
    middle = along_middle(mask)
    side = int(math.ceil(math.hypot(*mask.shape))) | 1
    mid = side // 2
    grid = np.arange(side, dtype=np.float32) - mid
    u, v = np.meshgrid(grid, grid)   # u along the closing direction, v across it; (0, 0) = centre of mass
    best, count = None, 0
    for deg in range(0, 180, ANGLE_STEP_DEG):
        a = math.radians(deg)
        d, n = (math.cos(a), math.sin(a)), (-math.sin(a), math.cos(a))
        rot = cv2.remap(mask, (centre[0] + u * d[0] + v * n[0]).astype(np.float32),
                        (centre[1] + u * d[1] + v * n[1]).astype(np.float32), cv2.INTER_NEAREST,
                        borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        # Metal anywhere across the finger width (rows v - half_w .. v + half_w), per column.
        band = cv2.dilate(rot, np.ones((2 * half_w + 1, 1), np.uint8)) > 0
        idx = np.arange(side)

        def first_last(occupied):
            """Per pixel: the last occupied column at or left of it, the first at or right of it."""
            prev = np.maximum.accumulate(np.where(occupied, idx, -1), axis=1)
            nxt = np.minimum.accumulate(np.where(occupied, idx, side)[:, ::-1], axis=1)[:, ::-1]
            return prev, nxt

        prev, nxt = first_last(band)
        row_prev, row_next = first_last(rot > 0)
        rows, cols = np.nonzero(rot)
        keep = (rows % STEP_MM == 0) & (cols % STEP_MM == 0)
        rows, cols = rows[keep], cols[keep]
        count += len(rows)
        lo = nxt[rows, np.clip(cols - reach, 0, side - 1)]
        hi = prev[rows, np.clip(cols + reach, 0, side - 1)]
        c = np.round((lo + hi) / 2).astype(int)
        # Re-centred on what lies between the fingers, the window must still hold exactly that.
        same = (nxt[rows, np.clip(c - reach, 0, side - 1)] == lo) & (prev[rows, np.clip(c + reach, 0, side - 1)] == hi)
        span = hi - lo + 1
        fits = same & (c - reach >= 0) & (c + reach < side) & (span <= gap - 2 * MARGIN_MM)
        failed["fits"] += int(np.count_nonzero(~fits))
        # Each line across the finger faces: where the metal starts and ends between lo and hi.
        through = fits.copy()
        widths, middles = [], []
        lo_c, hi_c = np.clip(lo, 0, side - 1), np.clip(hi, 0, side - 1)
        for k in range(-(half_w - THROUGH_MM), half_w - THROUGH_MM + 1):
            r = rows + k
            inside = (r >= 0) & (r < side)
            r = np.clip(r, 0, side - 1)
            start, stop = row_next[r, lo_c], row_prev[r, hi_c]
            through &= inside & (start <= stop)
            widths.append(stop - start + 1)
            middles.append((start + stop) / 2)
        widths, middles = np.array(widths), np.array(middles)
        # ... and nothing else lies between the fingers (a corner of another arm under their edge).
        even = (np.ptp(widths, axis=0) <= EVEN_MM) & (np.ptp(middles, axis=0) <= EVEN_MM) & \
               (span - widths.max(axis=0) <= EVEN_MM)
        failed["through"] += int(np.count_nonzero(fits & ~through))
        failed["even"] += int(np.count_nonzero(through & ~even))
        good = through & even
        if others.any():
            # Grip centres whose open outline (+ OTHERS_MM) would touch another object.
            orot = cv2.remap(others, (centre[0] + u * d[0] + v * n[0]).astype(np.float32),
                             (centre[1] + u * d[1] + v * n[1]).astype(np.float32), cv2.INTER_NEAREST,
                             borderMode=cv2.BORDER_CONSTANT, borderValue=0)
            across = int(math.ceil(gap / 2 + thick + OTHERS_MM))
            along = int(math.ceil(width / 2 + OTHERS_MM))
            blocked = cv2.dilate(orot, np.ones((2 * along + 1, 2 * across + 1), np.uint8)) > 0
            clear = ~blocked[rows, np.clip(c, 0, side - 1)]
            failed["others"] += int(np.count_nonzero(good & ~clear))
            good &= clear
        if not good.any():
            continue
        gu, gv, gspan = (c[good] - mid).astype(float), (rows[good] - mid).astype(float), span[good].astype(float)
        # The candidate pixel itself (on the metal) back in mask pixels, for its place along the length.
        pu, pv = (cols[good] - mid).astype(float), gv
        mx = np.clip(np.round(centre[0] + pu * d[0] + pv * n[0]).astype(int), 0, mask.shape[1] - 1)
        my = np.clip(np.round(centre[1] + pu * d[1] + pv * n[1]).astype(int), 0, mask.shape[0] - 1)
        dist = middle[my, mx]
        dist = np.where(np.isfinite(dist), dist, 1e5)
        # thin first, then the MIDDLE_STEP_MM step, then the narrower section, then nearest the middle
        rank = np.where(gspan <= THIN_MM, 0, 1) * 1e12 + np.floor(dist / MIDDLE_STEP_MM) * 1e7 + gspan * 1e4 + dist
        i = int(np.argmin(rank))
        key = (rank[i], deg)
        if best is None or key < best[0]:
            px = centre + gu[i] * np.array(d) + gv[i] * np.array(n)
            axis = deg + 90 if deg + 90 <= 90 else deg - 90
            best = (key, {"x_mm": float(px[0] + origin[0]), "y_mm": float(px[1] + origin[1]),
                          "angle_deg": float(axis), "width_mm": float(gspan[i]),
                          "thin": bool(gspan[i] <= THIN_MM), "offset_mm": float(dist[i])})
    return {"grip": best[1] if best else None, "failed": failed, "candidates": count}
