"""Build YOLO segmentation datasets from a recording's gt.json, split by object (track) into two folds.

usage: make_dataset.py RECORDING OUT_DIR
Fold "a" trains on the tracks in FIRST and is tested on the rest; fold "b" the other way round.
Frames showing tracks from both sides are left out, so no object is in both training and test.
Images are the belt strip (evaluate.BELT_CROP) at full resolution; cut objects are labelled too.
"""
import json
import sys
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parent))
import evaluate

CLASS_ID = {"knife": 0, "fork": 1, "spoon": 2}
FIRST = {0, 1, 2, 3, 4, 5}   # tracks of the first half of the 2026-10-25 run
MERGED = "merged"


def split(gt: dict):
    """(frames of FIRST tracks, frames of the other tracks), each without frames that mix the two."""
    first, second = [], []
    for index, objects in gt["frames"].items():
        tracks = {o["track"] for o in objects}
        if not tracks:
            continue
        if tracks <= FIRST:
            first.append(index)
        elif not tracks & FIRST:
            second.append(index)
    return sorted(first), sorted(second)


def write(recording: Path, gt: dict, frames, empty, out: Path) -> None:
    (out / "images").mkdir(parents=True, exist_ok=True)
    (out / "labels").mkdir(parents=True, exist_ok=True)
    x1, y1, x2, y2 = evaluate.BELT_CROP
    width, height = x2 - x1, y2 - y1
    for index in list(frames) + list(empty):
        objects = gt["frames"].get(index, [])
        if any(o["class"] == MERGED for o in objects):
            continue  # two touching objects in one outline: no clean label
        image = cv2.imread(str(recording / f"{index:06d}.jpg"))
        cv2.imwrite(str(out / "images" / f"{index:06d}.jpg"), image[y1:y2, x1:x2], [cv2.IMWRITE_JPEG_QUALITY, 92])
        lines = []
        for o in objects:
            points = " ".join(f"{(px - x1) / width:.5f} {(py - y1) / height:.5f}" for px, py in o["contour"])
            lines.append(f"{CLASS_ID[o['class']]} {points}")
        (out / "labels" / f"{index:06d}.txt").write_text("\n".join(lines))


def main():
    recording, out = Path(sys.argv[1]), Path(sys.argv[2])
    gt = evaluate.load(recording)
    first, second = split(gt)
    empty = gt["empty"]
    halves = {"first": (first, empty[::2]), "second": (second, empty[1::2])}
    for name, (frames, blanks) in halves.items():
        write(recording, gt, frames, blanks, out / name)
    names = {v: k for k, v in CLASS_ID.items()}
    for fold, (train, val) in {"a": ("first", "second"), "b": ("second", "first")}.items():
        (out / f"fold_{fold}.yaml").write_text(
            f"path: {out.resolve()}\ntrain: {train}/images\nval: {val}/images\nnames: {json.dumps(names)}\n")
    (out / "split.json").write_text(json.dumps({"first": first, "second": second}))
    print(f"first half: {len(first)} frames, second half: {len(second)} frames, {len(empty)} empty")


if __name__ == "__main__":
    main()
