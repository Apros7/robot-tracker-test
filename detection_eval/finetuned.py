"""Score fine-tuned models (train.py) on the half of the recording they were not trained on.

usage: finetuned.py RECORDING RUN_NAME [RUN_NAME...]   e.g. yolo26s-seg  (uses runs/<name>_a and _b)
Fold a is tested on the second half's frames, fold b on the first half's; the two are added up.
Each run is scored at the full recorded resolution and at the 640x480 camera mode (scale 1/3.2).
"""
import json
import sys
from pathlib import Path

import torch
from ultralytics import YOLO

sys.path.insert(0, str(Path(__file__).resolve().parent))
import evaluate

CONF = 0.25
NAMES = {0: "knife", 1: "fork", 2: "spoon"}


def predictor(weights: Path, imgsz: int):
    model = YOLO(str(weights))
    device = "cuda" if torch.cuda.is_available() else "cpu"

    def predict(crop):
        result = model.predict(crop, conf=CONF, imgsz=imgsz, verbose=False, device=device)[0]
        return [([float(v) for v in b.xyxy[0].tolist()], NAMES[int(b.cls[0])], float(b.conf[0])) for b in result.boxes]

    return predict


def combine(results):
    """Add up the counts of the two folds and recompute the rates."""
    out = {"recall": {}, "class_ok": {}}
    for c in evaluate.CLASSES:
        total = sum(r["objects"][c] for r in results)
        hits = sum((r["recall"][c] or 0) * r["objects"][c] for r in results)
        right = sum((r["class_ok"][c] or 0) * (r["recall"][c] or 0) * r["objects"][c] for r in results)
        out["recall"][c] = hits / total if total else None
        out["class_ok"][c] = right / hits if hits else None
    n = sum(sum(r["objects"].values()) for r in results)
    hits = sum(out["recall"][c] * sum(r["objects"][c] for r in results) for c in evaluate.CLASSES)
    out["recall"]["all"] = hits / n
    out["class_ok"]["all"] = sum(out["class_ok"][c] * out["recall"][c] * sum(r["objects"][c] for r in results) for c in evaluate.CLASSES) / hits
    out["false_per_frame"] = sum(r["false_per_frame"] for r in results) / len(results)
    out["ms"] = sum(r["ms"] for r in results) / len(results)
    out["objects"] = {c: sum(r["objects"][c] for r in results) for c in evaluate.CLASSES}
    return out


def main():
    recording = Path(sys.argv[1])
    dataset = recording / "dataset"
    split = json.loads((dataset / "split.json").read_text())
    gt = evaluate.load(recording)
    tests = {"a": (split["second"], gt["empty"][1::2]), "b": (split["first"], gt["empty"][::2])}
    saved_path = recording / "finetuned.json"
    saved = json.loads(saved_path.read_text()) if saved_path.exists() else {}
    for run in sys.argv[2:]:
        for label, scale, imgsz in (("2048x1536", 1.0, 1024), ("640x480", 1 / 3.2, 1024), ("640x480 imgsz 640", 1 / 3.2, 640)):
            results = []
            for fold, (frames, empty) in tests.items():
                weights = dataset / "runs" / f"{run}_{fold}" / "weights" / "last.pt"
                results.append(evaluate.evaluate(recording, predictor(weights, imgsz), scale, frames, empty))
            name = f"{run} fine-tuned, {label}"
            result = combine(results)
            print(evaluate.summary(name, result), flush=True)
            saved[name] = result
            saved_path.write_text(json.dumps(saved, indent=1))


if __name__ == "__main__":
    main()
