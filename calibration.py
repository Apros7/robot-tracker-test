"""Checkerboard calibration: first the lens, then the belt plane.

Lens: views of a flat checkerboard all over the image (centre, edges, corners,
some tilted) give the camera matrix and distortion. Frames are then undistorted,
so straight lines on the belt are straight in the image.

Belt plane: the same board lying flat on the belt gives many pixel points with
known millimetres. That homography is better than four clicked corners. Do the
lens first: the belt plane is measured in undistorted pixels.

The printable board (a PDF) fits an A5 sheet: 9 x 6 squares of 20 mm, 8 x 5 inner corners.
"""

from __future__ import annotations

import cv2
import numpy as np

PATTERN = (8, 5)  # inner corners per row, per column
SQUARE_MM = 20.0
MIN_VIEWS = 8
# Image directions for the page's choices.
DIRECTIONS = {"down": (0.0, 1.0), "up": (0.0, -1.0), "right": (1.0, 0.0), "left": (-1.0, 0.0)}
SIDES = {"left": (-1.0, 0.0), "right": (1.0, 0.0), "top": (0.0, -1.0), "bottom": (0.0, 1.0)}


def find_corners(frame: np.ndarray) -> np.ndarray | None:
    """Inner corners in pixels, row by row, or None when the whole board is not visible."""
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
    flags = cv2.CALIB_CB_NORMALIZE_IMAGE | cv2.CALIB_CB_EXHAUSTIVE | cv2.CALIB_CB_ACCURACY
    found, corners = cv2.findChessboardCornersSB(gray, PATTERN, flags)
    return corners.reshape(-1, 2).astype(np.float32) if found else None


def board_points(square_mm: float) -> np.ndarray:
    """Corner positions on the board in millimetres, in the same order as find_corners."""
    cols, rows = PATTERN
    return (np.mgrid[0:cols, 0:rows].T.reshape(-1, 2) * square_mm).astype(np.float32)


def calibrate_lens(views: list[np.ndarray], size: tuple[int, int]) -> dict:
    """Camera matrix and distortion from several views of the board."""
    if len(views) < MIN_VIEWS:
        raise ValueError(f"need at least {MIN_VIEWS} views, have {len(views)}")
    board = np.hstack([board_points(1.0), np.zeros((PATTERN[0] * PATTERN[1], 1), np.float32)])
    rms, matrix, dist, _, _ = cv2.calibrateCamera(
        [board] * len(views), [view.reshape(-1, 1, 2) for view in views], size, None, None
    )
    return {"size": list(size), "matrix": matrix.tolist(), "dist": dist.ravel().tolist(), "rms": float(rms), "views": len(views)}


class Undistorter:
    """Undistorts whole frames. Keeps the frame size. Without a "new_matrix" in the lens the
    distorted rim is cropped off; tag_calib's lens brings its own, which keeps the whole belt length.

    `scale` > 1 builds the maps for frames `scale` times the lens size (the full-res camera frame
    for a lens made for the view), with the same output geometry scaled up."""

    def __init__(self, lens: dict, scale: float = 1.0):
        base = tuple(lens["size"])
        self.size = (int(round(base[0] * scale)), int(round(base[1] * scale)))
        zoom = np.diag([scale, scale, 1.0])
        matrix = zoom @ np.array(lens["matrix"], np.float64)
        dist = np.array(lens["dist"], np.float64)
        if lens.get("new_matrix") is not None:
            new_matrix = zoom @ np.array(lens["new_matrix"], np.float64)
        else:
            new_matrix, _ = cv2.getOptimalNewCameraMatrix(matrix, dist, self.size, 0)
        self.maps = cv2.initUndistortRectifyMap(matrix, dist, None, new_matrix, self.size, cv2.CV_16SC2)

    def apply(self, frame: np.ndarray) -> np.ndarray:
        return cv2.remap(frame, self.maps[0], self.maps[1], cv2.INTER_LINEAR)


def belt_plane(corners: np.ndarray, square_mm: float, travel: str, zero_side: str, edge_offset_mm: float) -> dict:
    """Pixel points and belt millimetres from the board lying flat on the belt.

    x runs in the travel direction, starting at the board. y is measured across
    the belt from the edge on `zero_side`; `edge_offset_mm` is the distance from
    that belt edge to the board's printed pattern.
    """
    if travel not in DIRECTIONS or zero_side not in SIDES:
        raise ValueError("unknown travel direction or side")
    t, z = np.array(DIRECTIONS[travel]), np.array(SIDES[zero_side])
    if abs(float(t @ z)) > 0.5:
        raise ValueError("the y = 0 side has to be across the belt, not along it")
    board = board_points(square_mm)
    to_image, _ = cv2.findHomography(board, corners)
    centre = board.mean(axis=0)
    ends = cv2.perspectiveTransform(np.float32([centre, centre + (10, 0), centre + (0, 10)]).reshape(-1, 1, 2), to_image).reshape(-1, 2)
    axes = [(ends[1] - ends[0]) / np.linalg.norm(ends[1] - ends[0]), (ends[2] - ends[0]) / np.linalg.norm(ends[2] - ends[0])]
    along = 0 if abs(axes[0] @ t) >= abs(axes[1] @ t) else 1
    across = 1 - along
    x_mm = np.sign(axes[along] @ t) * board[:, along]
    y_mm = -np.sign(axes[across] @ z) * board[:, across]
    # The pattern's outer edge is one square beyond the outermost inner corners.
    x_mm = x_mm - x_mm.min()
    y_mm = y_mm - y_mm.min() + edge_offset_mm + square_mm
    return {"pixel_pts": corners.tolist(), "belt_mm": np.column_stack([x_mm, y_mm]).tolist()}


def printable_board() -> bytes:
    """Vector PDF of the board on an A5 landscape page, so it prints at true size."""
    pt = 72 / 25.4
    page_w, page_h = 210, 148
    cols, rows = PATTERN[0] + 1, PATTERN[1] + 1
    left, bottom = (page_w - cols * SQUARE_MM) / 2, (page_h - rows * SQUARE_MM) / 2 - 3
    ops = ["0 g"]
    for r in range(rows):
        for c in range(cols):
            if (r + c) % 2 == 0:
                x, y = (left + c * SQUARE_MM) * pt, (bottom + r * SQUARE_MM) * pt
                ops.append(f"{x:.3f} {y:.3f} {SQUARE_MM * pt:.3f} {SQUARE_MM * pt:.3f} re f")
    text = f"{SQUARE_MM:.0f} mm squares, {PATTERN[0]}x{PATTERN[1]} inner corners. Print at 100% (actual size), then measure a square."
    ops.append(f"BT /F1 8 Tf {left * pt:.3f} {(page_h - 8) * pt:.3f} Td ({text}) Tj ET")
    content = "\n".join(ops).encode()
    objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 {page_w * pt:.3f} {page_h * pt:.3f}] "
        f"/Contents 4 0 R /Resources << /Font << /F1 5 0 R >> >> >>".encode(),
        b"<< /Length " + str(len(content)).encode() + b" >>\nstream\n" + content + b"\nendstream",
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
    ]
    out = bytearray(b"%PDF-1.4\n")
    offsets = []
    for number, body in enumerate(objects, start=1):
        offsets.append(len(out))
        out += f"{number} 0 obj\n".encode() + body + b"\nendobj\n"
    xref = len(out)
    out += f"xref\n0 {len(objects) + 1}\n0000000000 65535 f \n".encode()
    out += b"".join(f"{offset:010d} 00000 n \n".encode() for offset in offsets)
    out += f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n".encode()
    return bytes(out)
