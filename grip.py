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
MARGIN_MM = 12.0          # what's gripped stays this far inside each open fingertip (jitter buffer)
CLEARANCE_MM = 3.0        # no metal within this of the outside of a fingertip
THROUGH_MM = 2            # 'through': metal across the finger width, all but this at each side
EVEN_MM = 3               # 'even': the section's width and middle vary at most this under the fingers
THIN_MM = 25.0            # grips at most this wide are preferred
MIDDLE_STEP_MM = 10.0     # distances from the middle along the length are compared in steps of this
TIP_MARGIN_MM = 22.0      # prefer staying at least this far inward from either end of the piece (avoid tip misses)
OTHERS_MM = 5.0           # 'others': other objects stay this far outside the open gripper's outline
STONE_BLOCK_MM = 6.0      # height above belt (mm) that counts as "clear belt" vs stone under a fingertip
STONE_HARD_MM = 38.0      # hard safety cap (mm): don't slam an open fingertip onto a boulder taller than this
STONE_BETWEEN_MM = 8.0    # height above belt (mm) between the open jaws that counts as a stone/mixed grip
STONE_CLEAR_MM = 6.0      # immediate clearance (mm) around each landing fingertip against stones
STONE_BUFFER_MM = 16.0    # extra jitter buffer (mm) around landing fingertips preferred away from tall (>=12 mm) stones
DEPTH_MIN_VALID = 0.20    # ignore height_grid if fewer than this fraction of local pixels have valid depth


def rasterise(polygon_mm, pad: float) -> tuple[np.ndarray, np.ndarray]:
    """The filled outline at 1 mm per pixel (uint8 0/1, rows = y) and the belt mm of pixel (0, 0)."""
    pts = np.asarray(polygon_mm, np.float64).reshape(-1, 2)
    origin = np.floor(pts.min(axis=0) - pad)
    size = np.ceil(pts.max(axis=0) + pad - origin).astype(int) + 1
    mask = np.zeros((size[1], size[0]), np.uint8)
    cv2.fillPoly(mask, [np.round(pts - origin).astype(np.int32)], 1)
    return mask, origin


def along_middle_and_ends(mask: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    """Per pixel of `mask`: (offset from middle along length, distance to nearest end along length, total geodesic length)."""
    ys, xs = np.nonzero(mask)
    mid_out = np.full(mask.shape, np.inf)
    end_out = np.zeros(mask.shape, dtype=np.float64)
    if len(ys) == 0:
        return mid_out, end_out, 0.0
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
    mid_out[ys, xs] = np.abs(da - db) / 2
    end_out[ys, xs] = np.minimum(da, db)
    finite = np.isfinite(da)
    total_len = float(da[b]) if finite[b] else 0.0
    return mid_out, end_out, total_len


def along_middle(mask: np.ndarray) -> np.ndarray:
    """Per pixel of the mask, how far it is from the middle along the object's length, in mm:
    |dA - dB| / 2 with dA, dB the distances along the metal (8-connected) to the two ends A and B
    (A farthest from the centre of mass, B farthest from A). inf off the mask or where unreachable."""
    return along_middle_and_ends(mask)[0]


HEAVY_REACH_DIFF_MM = 5.0    # wider side wins when lateral reach from grip centerline differs by >= this
HEAVY_BULGE_MM = 4.0         # ... and sticks out at least this far beyond the gripped half-width
HEAVY_COM_MM = 3.0           # otherwise, center-of-mass offset along grip axis >= this picks the heavier side


def _heavy_side(mask: np.ndarray, px: np.ndarray, angle_deg: float, grip_width_mm: float) -> int:
    """Direction along the grip axis (+1 = +along, -1 = -along, 0 = symmetric) holding the
    bulkier/heavier end of the object, so belt_pick can orient it OUTWARD toward the throw edge
    (preventing wide heads or heavy ends from passing through the opening jaws)."""
    ys, xs = np.nonzero(mask)
    if len(xs) == 0:
        return 0
    a = math.radians(angle_deg)
    along_x, along_y = math.cos(a), math.sin(a)
    close_x, close_y = -along_y, along_x
    dx = xs.astype(np.float64) - float(px[0])
    dy = ys.astype(np.float64) - float(px[1])
    s_along = dx * along_x + dy * along_y
    t_close = np.abs(dx * close_x + dy * close_y)
    pos = s_along > 4.0
    neg = s_along < -4.0
    pos_reach = float(t_close[pos].max()) if pos.any() else 0.0
    neg_reach = float(t_close[neg].max()) if neg.any() else 0.0
    if abs(pos_reach - neg_reach) >= HEAVY_REACH_DIFF_MM and max(pos_reach, neg_reach) >= grip_width_mm / 2.0 + HEAVY_BULGE_MM:
        return 1 if pos_reach > neg_reach else -1
    com_along = float(s_along.mean())
    if abs(com_along) >= HEAVY_COM_MM:
        return 1 if com_along > 0.0 else -1
    return 0


def _downsample_max(arr: np.ndarray, factor: int) -> np.ndarray:
    """Block max-pool by `factor` (pads right/bottom by 0 if needed) so thin metal & tall stones never shrink."""
    if factor <= 1:
        return arr
    h, w = arr.shape[:2]
    nh = (h + factor - 1) // factor
    nw = (w + factor - 1) // factor
    ph, pw = nh * factor, nw * factor
    if ph != h or pw != w:
        padded = np.zeros((ph, pw), dtype=arr.dtype)
        padded[:h, :w] = arr
    else:
        padded = arr
    return padded.reshape(nh, factor, nw, factor).max(axis=(1, 3))


def _dilate_box(img: np.ndarray, kh: int, kw: int) -> np.ndarray:
    """Separable rectangular dilation: mathematically identical to 2D box dilation, ~15-20x faster."""
    out = cv2.dilate(img, np.ones((max(1, kh), 1), np.uint8)) if kh > 1 else img
    return cv2.dilate(out, np.ones((1, max(1, kw)), np.uint8)) if kw > 1 else out


def _affine_rot(centre: np.ndarray, d: tuple[float, float], n: tuple[float, float], mid: int) -> np.ndarray:
    """2x3 warpAffine matrix mapping source (x, y) -> rotated (col, row) where col=u+mid, row=v+mid."""
    # Inverse of map_x = cx + (col-mid)*dx + (row-mid)*nx, map_y = cy + (col-mid)*dy + (row-mid)*ny
    # Since [d, n] is orthonormal: col = (x-cx)*dx + (y-cy)*dy + mid, row = (x-cx)*nx + (y-cy)*ny + mid
    cx, cy = float(centre[0]), float(centre[1])
    dx, dy = float(d[0]), float(d[1])
    nx, ny = float(n[0]), float(n[1])
    return np.array([
        [dx, dy, mid - cx * dx - cy * dy],
        [nx, ny, mid - cx * nx - cy * ny],
    ], dtype=np.float32)


def choose(polygon_mm, spec=gripper_spec, obstacles=(), height_grid=None,
           height_map=None, H_view_to_mm=None) -> dict:
    """The grip for an outline in belt mm, away from `obstacles` (other outlines in belt mm) and, when
    a height map is given (`height_grid` on the local 1 mm grid, or `height_map` + `H_view_to_mm`),
    away from stones/clumps that would block the open fingers from landing beside the piece.
    Returns {"grip": None or {x_mm, y_mm, angle_deg, width_mm, thin, offset_mm, ...},
    "failed": {check: count}, "candidates": n}."""
    gap, thick, width = spec.OPEN_GAP_MM, spec.FINGER_THICK_MM, spec.TOOL_WIDTH_MM
    reach_mm = gap / 2 + thick + CLEARANCE_MM
    half_w_mm = width / 2
    mask1, origin = rasterise(polygon_mm, int(math.ceil(reach_mm)) + int(round(half_w_mm)) + OTHERS_MM + 4)
    others1 = np.zeros_like(mask1)
    for obstacle in obstacles:
        pts = np.asarray(obstacle, np.float64).reshape(-1, 2)
        if len(pts) >= 3:
            cv2.fillPoly(others1, [np.round(pts - origin).astype(np.int32)], 1)
    others1[mask1 > 0] = 0

    if height_grid is None and height_map is not None and H_view_to_mm is not None:
        import depth_grip
        height_grid = depth_grip.local_height_grid(height_map, mask1.shape, origin, H_view_to_mm)

    use_depth = False
    stone_height1 = shadow_hole1 = None
    hgrid1 = None
    if height_grid is not None and height_grid.shape == mask1.shape:
        valid_h = np.isfinite(height_grid)
        if float(valid_h.mean()) >= DEPTH_MIN_VALID:
            use_depth = True
            hgrid1 = height_grid
            metal_rim = cv2.dilate(mask1, np.ones((3, 3), np.uint8)) > 0
            raw_h = np.where(valid_h & ~metal_rim, np.maximum(0.0, height_grid), 0.0).astype(np.float32)
            stone_height1 = np.where(raw_h >= 3.0, raw_h, 0.0).astype(np.float32)
            shadow_hole1 = ((~valid_h) & ~metal_rim).astype(np.uint8)

    failed = {"fits": 0, "through": 0, "even": 0, "others": 0, "stones": 0}
    if not mask1.any():
        return {"grip": None, "failed": failed, "candidates": 0}

    # Work on a 2 mm/px block-max grid when mask is large (~6-8x faster on Jetson CPU, +-1 mm accuracy)
    ds = 2 if max(mask1.shape) >= 120 else 1
    mask = _downsample_max(mask1, ds)
    others = _downsample_max(others1, ds) if others1.any() else np.zeros_like(mask)
    stone_height = _downsample_max(stone_height1, ds) if use_depth else None
    shadow_hole = _downsample_max(shadow_hole1, ds) if use_depth else None

    m = cv2.moments(mask, binaryImage=True)
    if m["m00"] < 1:
        return {"grip": None, "failed": failed, "candidates": 0}
    centre = np.array([m["m10"] / m["m00"], m["m01"] / m["m00"]])   # grid pixels
    middle_px, end_dist_px, total_len_px = along_middle_and_ends(mask)
    middle = middle_px * ds
    end_dist_map = end_dist_px * ds
    total_len = total_len_px * ds
    tip_target = min(TIP_MARGIN_MM, 0.35 * total_len) if total_len > 0 else 0.0

    reach = int(math.ceil(reach_mm / ds))
    half_w = max(1, int(round(half_w_mm / ds)))
    through_px = max(1, int(round(THROUGH_MM / ds)))
    step_px = max(1, int(round(STEP_MM / ds)))
    even_px = EVEN_MM / ds
    max_span_mm = gap - 2 * MARGIN_MM

    side = int(math.ceil(math.hypot(*mask.shape))) | 1
    mid = side // 2
    idx = np.arange(side, dtype=np.int32)
    band_k = np.ones((2 * half_w + 1, 1), np.uint8)
    has_others = bool(others.any())
    if has_others:
        o_across = int(math.ceil((gap / 2 + thick + OTHERS_MM) / ds))
        o_along = int(math.ceil((width / 2 + OTHERS_MM) / ds))
    if use_depth:
        inner = int(round((gap / 2) / ds))
        pad_c = max(1, int(math.ceil(STONE_CLEAR_MM / ds)))
        fp_thick = max(1, int(math.ceil((thick + STONE_CLEAR_MM) / ds)))
        k_h = 2 * (half_w + pad_c) + 1
        k_w = fp_thick + pad_c + 1
        pad_b = max(1, int(math.ceil(STONE_BUFFER_MM / ds)))
        kb_h = 2 * (half_w + pad_b) + 1
        kb_w = max(1, int(math.ceil((thick + 2 * STONE_BUFFER_MM) / ds))) + 1
        fp_area = max(1.0, float(k_h * k_w))

    def first_last(occupied):
        prev = np.maximum.accumulate(np.where(occupied, idx, -1), axis=1)
        nxt = np.minimum.accumulate(np.where(occupied, idx, side)[:, ::-1], axis=1)[:, ::-1]
        return prev, nxt

    def boxsum(S, r0, r1, c0, c1):
        r0 = np.clip(r0, 0, side)
        r1 = np.clip(r1, 0, side)
        c0 = np.clip(c0, 0, side)
        c1 = np.clip(c1, 0, side)
        return S[r1, c1] - S[r0, c1] - S[r1, c0] + S[r0, c0]

    best, count = None, 0
    for deg in range(0, 180, ANGLE_STEP_DEG):
        a = math.radians(deg)
        d, n = (math.cos(a), math.sin(a)), (-math.sin(a), math.cos(a))
        M = _affine_rot(centre, d, n, mid)
        rot = cv2.warpAffine(mask, M, (side, side), flags=cv2.INTER_NEAREST,
                             borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        band = cv2.dilate(rot, band_k) > 0
        prev, nxt = first_last(band)
        row_prev, row_next = first_last(rot > 0)
        rows, cols = np.nonzero(rot)
        if step_px > 1:
            keep = (rows % step_px == 0) & (cols % step_px == 0)
            rows, cols = rows[keep], cols[keep]
        count += len(rows)
        if len(rows) == 0:
            continue
        lo = nxt[rows, np.clip(cols - reach, 0, side - 1)]
        hi = prev[rows, np.clip(cols + reach, 0, side - 1)]
        c = np.round((lo + hi) / 2).astype(np.int32)
        same = (nxt[rows, np.clip(c - reach, 0, side - 1)] == lo) & (prev[rows, np.clip(c + reach, 0, side - 1)] == hi)
        span_px = hi - lo + 1
        span_mm = span_px * ds
        fits = same & (c - reach >= 0) & (c + reach < side) & (span_mm <= max_span_mm)
        failed["fits"] += int(np.count_nonzero(~fits))
        through = fits.copy()
        widths, middles = [], []
        lo_c, hi_c = np.clip(lo, 0, side - 1), np.clip(hi, 0, side - 1)
        k_lim = max(0, half_w - through_px)
        for k in range(-k_lim, k_lim + 1):
            r = rows + k
            inside = (r >= 0) & (r < side)
            r = np.clip(r, 0, side - 1)
            start, stop = row_next[r, lo_c], row_prev[r, hi_c]
            through &= inside & (start <= stop)
            widths.append(stop - start + 1)
            middles.append((start + stop) * 0.5)
        widths, middles = np.array(widths), np.array(middles)
        even = (np.ptp(widths, axis=0) <= even_px + 0.5) & (np.ptp(middles, axis=0) <= even_px + 0.5) &                (span_px - widths.max(axis=0) <= even_px + 0.5)
        failed["through"] += int(np.count_nonzero(fits & ~through))
        failed["even"] += int(np.count_nonzero(through & ~even))
        good = through & even
        if not good.any():
            continue
        if has_others:
            orot = cv2.warpAffine(others, M, (side, side), flags=cv2.INTER_NEAREST,
                                  borderMode=cv2.BORDER_CONSTANT, borderValue=0)
            blocked = _dilate_box(orot, 2 * o_along + 1, 2 * o_across + 1) > 0
            clear = ~blocked[rows, np.clip(c, 0, side - 1)]
            failed["others"] += int(np.count_nonzero(good & ~clear))
            good &= clear
            if not good.any():
                continue

        # Slice down to only surviving `good` candidates before depth scoring!
        g_rows, g_cols, g_c, g_span_mm = rows[good], cols[good], c[good], span_mm[good].astype(np.float64)
        n_g = len(g_rows)
        land_tier = np.zeros(n_g, dtype=np.float64)
        land_cost = np.zeros(n_g, dtype=np.float64)
        buf_cost = np.zeros(n_g, dtype=np.float64)
        btw_tier = np.zeros(n_g, dtype=np.float64)
        shadow_penalty = np.zeros(n_g, dtype=np.float64)
        land_max_arr = np.zeros(n_g, dtype=np.float64)
        is_mixed = np.zeros(n_g, dtype=bool)
        if use_depth:
            r_h = cv2.warpAffine(stone_height, M, (side, side), flags=cv2.INTER_NEAREST,
                                 borderMode=cv2.BORDER_CONSTANT, borderValue=0.0)
            r_shd = cv2.warpAffine(shadow_hole, M, (side, side), flags=cv2.INTER_NEAREST,
                                   borderMode=cv2.BORDER_CONSTANT, borderValue=0)
            r_btw = (r_h >= STONE_BETWEEN_MM).astype(np.uint8)

            h_dil = _dilate_box(r_h, k_h, k_w)
            left_col = np.clip(g_c - inner - (fp_thick - pad_c) // 2, 0, side - 1)
            right_col = np.clip(g_c + inner + (fp_thick - pad_c) // 2, 0, side - 1)
            land_max_arr = np.maximum(h_dil[g_rows, left_col], h_dil[g_rows, right_col]).astype(np.float64)

            h_buf = _dilate_box(r_h, kb_h, kb_w)
            buf_max = np.maximum(h_buf[g_rows, left_col], h_buf[g_rows, right_col]).astype(np.float64)
            buf_cost = np.where(buf_max >= 12.0, buf_max, 0.0)

            S_h = cv2.integral(r_h, sdepth=cv2.CV_64F)
            S_btw = cv2.integral(r_btw, sdepth=cv2.CV_32S)
            S_shd = cv2.integral(r_shd, sdepth=cv2.CV_32S)

            r0, r1 = g_rows - half_w - pad_c, g_rows + half_w + pad_c + 1
            left_mean = boxsum(S_h, r0, r1, g_c - inner - fp_thick, g_c - inner + pad_c + 1) / fp_area
            right_mean = boxsum(S_h, r0, r1, g_c + inner - pad_c, g_c + inner + fp_thick + 1) / fp_area
            land_mean = 0.5 * (left_mean + right_mean)

            btw_st = boxsum(S_btw, g_rows - half_w, g_rows + half_w + 1, g_c - inner + pad_c, g_c + inner - pad_c)
            stone_w_mm = (btw_st / max(1.0, float(2 * half_w + 1))) * ds

            hard_ok = (land_max_arr < STONE_HARD_MM) & ((g_span_mm + stone_w_mm) <= max_span_mm)
            failed["stones"] += int(np.count_nonzero(~hard_ok))
            if not hard_ok.any():
                continue
            g_rows, g_cols, g_c, g_span_mm = g_rows[hard_ok], g_cols[hard_ok], g_c[hard_ok], g_span_mm[hard_ok]
            land_max_arr = land_max_arr[hard_ok]
            buf_cost = buf_cost[hard_ok]
            land_mean = land_mean[hard_ok]
            btw_st = btw_st[hard_ok]

            land_tier = np.where(land_max_arr < STONE_BLOCK_MM, 0.0, 1.0 + np.floor((land_max_arr - STONE_BLOCK_MM) / 4.0))
            land_cost = land_max_arr + 2.0 * land_mean
            is_mixed = btw_st > 0
            btw_tier = np.where(is_mixed, 1.0, 0.0)

            r0_h, r1_h = g_rows - half_w - pad_c, g_rows + half_w + pad_c + 1
            left_sh = boxsum(S_shd, r0_h, r1_h, g_c - inner - fp_thick, g_c - inner + pad_c + 1)
            right_sh = boxsum(S_shd, r0_h, r1_h, g_c + inner - pad_c, g_c + inner + fp_thick + 1)
            shadow_penalty = np.minimum(1.0, (left_sh + right_sh) / (2.0 * fp_area))

        gu = (g_c - mid).astype(np.float64)
        gv = (g_rows - mid).astype(np.float64)
        pu = (g_cols - mid).astype(np.float64)
        mx = np.clip(np.round(centre[0] + pu * d[0] + gv * n[0]).astype(int), 0, mask.shape[1] - 1)
        my = np.clip(np.round(centre[1] + pu * d[1] + gv * n[1]).astype(int), 0, mask.shape[0] - 1)
        dist = middle[my, mx]
        dist = np.where(np.isfinite(dist), dist, 1e5)
        end_d = end_dist_map[my, mx]
        tip_shortfall = np.maximum(0.0, tip_target - end_d)
        rank = (land_tier * 1e16
                + btw_tier * 1e14
                + np.where(g_span_mm <= THIN_MM, 0, 1) * 1e12
                + (buf_cost >= 12.0).astype(np.float64) * 5e11
                + np.floor(tip_shortfall / 4.0) * 1e11
                + np.round(land_cost + 0.5 * buf_cost, 1) * 1e9
                + np.floor(dist / MIDDLE_STEP_MM) * 1e7
                + shadow_penalty * 5e5
                + g_span_mm * 1e4
                + dist)
        i = int(np.argmin(rank))
        key = (float(rank[i]), deg)
        if best is None or key < best[0]:
            px_g = centre + gu[i] * np.array(d) + gv[i] * np.array(n)
            px_mm = px_g * ds + (0.5 * (ds - 1))
            axis = deg + 90 if deg + 90 <= 90 else deg - 90
            grip_info = {
                "x_mm": float(px_mm[0] + origin[0]), "y_mm": float(px_mm[1] + origin[1]),
                "angle_deg": float(axis), "width_mm": float(g_span_mm[i]),
                "thin": bool(g_span_mm[i] <= THIN_MM), "offset_mm": float(dist[i]),
            }
            if use_depth:
                lmax = round(float(land_max_arr[i]), 1)
                grip_info["depth_used"] = True
                grip_info["land_max_mm"] = lmax
                if lmax >= STONE_BLOCK_MM:
                    grip_info["depth_kind"] = "low-stone"
                elif bool(is_mixed[i]):
                    grip_info["depth_kind"] = "mixed"
                else:
                    grip_info["depth_kind"] = "clean"
                gx_i, gy_i = int(round(px_mm[0])), int(round(px_mm[1]))
                r_lo, r_hi = max(0, gy_i - 60), min(hgrid1.shape[0], gy_i + 61)
                c_lo, c_hi = max(0, gx_i - 60), min(hgrid1.shape[1], gx_i + 61)
                patch_h = hgrid1[r_lo:r_hi, c_lo:c_hi]
                patch_v = np.isfinite(patch_h) & (mask1[r_lo:r_hi, c_lo:c_hi] == 0)
                grip_info["max_stone_mm"] = round(float(np.percentile(patch_h[patch_v], 98)), 1) if patch_v.any() else 0.0
            best = (key, grip_info)
    if best is not None:
        g = best[1]
        g["heavy_side"] = _heavy_side(
            mask1,
            np.array([g["x_mm"] - origin[0], g["y_mm"] - origin[1]], dtype=np.float64),
            g["angle_deg"],
            g["width_mm"],
        )
    return {"grip": best[1] if best else None, "failed": failed, "candidates": count}
