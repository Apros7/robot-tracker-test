"""Fine-tune a YOLO segmentation model on one fold made by make_dataset.py.

usage: train.py DATASET_DIR FOLD(a|b|all) [weights] [epochs] [imgsz]
Runs land in DATASET_DIR/runs/<weights stem>_<fold>/weights/best.pt.
Validation is off (it runs out of memory on the 8 GB Jetson); score with evaluate.py instead.
Objects lie at any angle on the belt, so the training rotates (degrees=180) and flips both ways.
"""
import sys
from pathlib import Path

from ultralytics import YOLO

dataset, fold = Path(sys.argv[1]).resolve(), sys.argv[2]
weights = sys.argv[3] if len(sys.argv) > 3 else "yolo26s-seg.pt"
epochs = int(sys.argv[4]) if len(sys.argv) > 4 else 60
imgsz = int(sys.argv[5]) if len(sys.argv) > 5 else 1024
model = YOLO(weights)
model.train(
    data=str(dataset / f"fold_{fold}.yaml"), epochs=epochs, imgsz=imgsz, batch=2, workers=1,
    degrees=180, flipud=0.5, fliplr=0.5, scale=0.3, mosaic=1.0, close_mosaic=10,
    project=str(dataset / "runs"), name=f"{Path(weights).stem}_{fold}", exist_ok=True,
    plots=False, verbose=False, amp=True, val=False,  # validation at batch 4 runs out of the Jetson's shared memory
)
