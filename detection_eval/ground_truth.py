"""Ground-truth outlines of the objects in a recording, from the difference to the empty belt.

The belt is plain blue, so anything that differs from the median empty-belt frame by more than
DIFF (per channel, 0..255) is an object, except glare: light-blue haze (hue 95..115, saturation
over 20, value over 195) that the cutlery reflects onto the belt. Works on full-resolution frames.
"""
import cv2
import numpy as np

DIFF = 45
BELT_X = (680, 1355)      # belt columns at 2048x1536 (outside is the frame and rails)
MIN_AREA = 4000           # px at 2048x1536 (a fork is ~25000)


def background(frames) -> np.ndarray:
    return np.median(np.stack(frames), axis=0).astype(np.uint8)


def object_mask(image: np.ndarray, bg: np.ndarray) -> np.ndarray:
    diff = cv2.absdiff(image, bg).max(axis=2) > DIFF
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    glare = (h >= 95) & (h <= 115) & (s > 20) & (v > 195)
    mask = (diff & ~glare).astype(np.uint8)
    mask[:, :BELT_X[0]] = 0
    mask[:, BELT_X[1]:] = 0
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    return cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8))


def objects(image: np.ndarray, bg: np.ndarray) -> list[dict]:
    """Outlines (full-res pixels), boxes (x1, y1, x2, y2) and whether the object is cut by the image edge."""
    contours, _ = cv2.findContours(object_mask(image, bg), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    height = image.shape[0]
    out = []
    for c in contours:
        area = cv2.contourArea(c)
        if area < MIN_AREA:
            continue
        x, y, w, h = cv2.boundingRect(c)
        out.append({"contour": c.reshape(-1, 2), "box": (x, y, x + w, y + h), "area": area,
                    "cut": y <= 2 or y + h >= height - 2})
    return out
