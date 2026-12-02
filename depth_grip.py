"""Fast real-time belt height map and local-grid depth obstruction helpers for live.py + grip.py.

Uses the Orbbec Gemini 336L's empty-belt depth reference (grip_runs/belt_refs/<latest>/ref.json +
camera.json) to turn each aligned depth frame into a 640x400 height-above-belt map (mm) in < 1 ms
on CPU, with zero dependence on belt colour (works on both dark rubber and blue belts).

For each tracked metal outline, `local_height_grid` warps the view height map directly onto
grip.choose's tiny 1 mm local grid (~180x180) in < 0.3 ms so grip.choose can place both open
fingertips on clear belt away from neighbouring stones.
"""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent
REFS = ROOT / "grip_runs" / "belt_refs"
MIN_HEIGHT_MM = -25.0   # depth readings far below the belt plane are sensor noise -> invalid
MAX_HEIGHT_MM = 250.0   # readings absurdly above the belt (e.g. arm/tubes) -> invalid


def _bowl_terms(rays: np.ndarray) -> np.ndarray:
    x, y = rays[..., 0], rays[..., 1]
    r2 = x * x + y * y
    return np.stack([np.ones_like(x), x, y, x * x, x * y, y * y, r2 * r2], axis=-1)


def _view_rays(cam: dict, view_size: tuple[int, int]) -> np.ndarray:
    """Undistorted unit-z rays (H, W, 3) at `view_size` (w, h) scaled from full-res `cam` intrinsics."""
    vw, vh = int(view_size[0]), int(view_size[1])
    # Full camera intrinsics are for 1280x800 (cx ~ 640); infer scale from cx/vw.
    scale_x = float(cam.get("width", round(cam["cx"] * 2 / 64) * 64 or 1280)) / vw
    scale_y = float(cam.get("height", round(cam["cy"] * 2 / 64) * 64 or 800)) / vh
    if abs(scale_x - scale_y) > 0.25:
        scale_x = scale_y = max(1.0, round(cam["cx"] * 2 / vw))
    K = np.array([
        [cam["fx"] / scale_x, 0.0, cam["cx"] / scale_x],
        [0.0, cam["fy"] / scale_y, cam["cy"] / scale_y],
        [0.0, 0.0, 1.0],
    ], dtype=np.float64)
    uv = np.stack(np.meshgrid(np.arange(vw), np.arange(vh)), -1).reshape(-1, 1, 2).astype(np.float64)
    dist = np.array(cam.get("dist", [0.0] * 8), dtype=np.float64)
    xy = cv2.undistortPoints(uv, K, dist).reshape(vh, vw, 2)
    return np.dstack([xy, np.ones((vh, vw), dtype=np.float64)])


def latest_reference(refs_dir: Path = REFS) -> Path | None:
    if not refs_dir.exists():
        return None
    refs = sorted(d for d in refs_dir.glob("*") if (d / "ref.json").exists() and (d / "camera.json").exists())
    return refs[-1] if refs else None


class DepthHeightMap:
    """Precomputed ray-plane lookup that converts aligned depth_mm -> height above belt (mm) in < 1 ms."""

    def __init__(self, n, p0, cam: dict, bowl=None, view_size: tuple[int, int] = (640, 400), source: str = ""):
        self.view_size = (int(view_size[0]), int(view_size[1]))
        self.source = source
        n_vec = np.asarray(n, dtype=np.float64)
        p0_vec = np.asarray(p0, dtype=np.float64)
        rays = _view_rays(cam, self.view_size)
        # Height above plane = (R * depth - p0) @ n - bowl = depth * (R @ n) - (p0 @ n) - bowl
        self._rn = (rays @ n_vec).astype(np.float32)
        self._d0 = float(p0_vec @ n_vec)
        if bowl is not None:
            self._bowl = (_bowl_terms(rays) @ np.asarray(bowl, dtype=np.float64)).astype(np.float32)
        else:
            self._bowl = np.zeros((self.view_size[1], self.view_size[0]), dtype=np.float32)

    @classmethod
    def from_reference(cls, ref_dir: Path | None = None, view_size: tuple[int, int] = (640, 400)) -> "DepthHeightMap | None":
        ref = ref_dir if ref_dir is not None else latest_reference()
        if ref is None or not (ref / "ref.json").exists() or not (ref / "camera.json").exists():
            return None
        info = json.loads((ref / "ref.json").read_text(encoding="utf-8"))
        cam = json.loads((ref / "camera.json").read_text(encoding="utf-8"))
        return cls(info["n"], info["p0"], cam, info.get("bowl"), view_size=view_size, source=ref.name)

    def height_mm(self, depth_mm: np.ndarray) -> np.ndarray:
        """Aligned depth image (mm, 0 = no depth) -> float32 height above belt (mm, nan = invalid) at view_size."""
        vw, vh = self.view_size
        d = np.asarray(depth_mm, dtype=np.float32)
        if d.shape != (vh, vw):
            d = cv2.resize(d, (vw, vh), interpolation=cv2.INTER_NEAREST)
        valid = d > 0.0
        h = np.where(valid, d * self._rn - self._d0 - self._bowl, np.nan).astype(np.float32)
        h[(h < MIN_HEIGHT_MM) | (h > MAX_HEIGHT_MM)] = np.nan
        return h


def local_height_grid(
    height_map: np.ndarray,
    mask_shape: tuple[int, int],
    origin_mm,
    H_view_to_mm: np.ndarray,
) -> np.ndarray:
    """Warp a view-space height map (H_view, W_view, mm, nan = invalid) onto grip.choose's local
    1 mm/px grid (rows = y_mm - origin[1], cols = x_mm - origin[0]). Returns float32 with nan where invalid."""
    gh, gw = int(mask_shape[0]), int(mask_shape[1])
    ox, oy = float(origin_mm[0]), float(origin_mm[1])
    # Map local grid pixel (col, row) -> belt mm (col + ox, row + oy) -> view pixel
    T_grid_to_mm = np.array([[1.0, 0.0, ox], [0.0, 1.0, oy], [0.0, 0.0, 1.0]], dtype=np.float64)
    H_view_to_grid = np.linalg.inv(T_grid_to_mm) @ np.asarray(H_view_to_mm, dtype=np.float64)
    valid_src = np.isfinite(height_map).astype(np.uint8)
    clean_src = np.where(valid_src > 0, height_map, 0.0).astype(np.float32)
    valid_g = cv2.warpPerspective(valid_src, H_view_to_grid, (gw, gh), flags=cv2.INTER_NEAREST,
                                  borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    height_g = cv2.warpPerspective(clean_src, H_view_to_grid, (gw, gh), flags=cv2.INTER_NEAREST,
                                   borderMode=cv2.BORDER_CONSTANT, borderValue=0.0)
    return np.where(valid_g > 0, height_g, np.nan).astype(np.float32)
