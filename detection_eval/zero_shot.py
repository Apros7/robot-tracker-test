"""Score YOLOE (open vocabulary, no training) at several resolutions and prompts on a recording.

usage: zero_shot.py RECORDING [config names...]
Prints one summary line per configuration and saves the results to RECORDING/zero_shot.json.
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch
from ultralytics import YOLOE

import evaluate

PROMPTS = {
    "live": (["fork", "knife", "spoon", "cutlery"], {"fork": "fork", "knife": "knife", "spoon": "spoon"}),
    "metal": (["metal fork", "metal knife", "metal spoon"], {"metal fork": "fork", "metal knife": "knife", "metal spoon": "spoon"}),
    "table": (["table fork", "table knife", "spoon"], {"table fork": "fork", "table knife": "knife", "spoon": "spoon"}),
}
# name: (weights, prompt set, scale of the recording, imgsz)
CONFIGS = {
    "live 640x480, imgsz 640": ("yoloe-26l-seg.pt", "live", 1 / 3.2, 640),
    "2048x1536, imgsz 640": ("yoloe-26l-seg.pt", "live", 1.0, 640),
    "2048x1536, imgsz 1024": ("yoloe-26l-seg.pt", "live", 1.0, 1024),
    "2048x1536, imgsz 1280": ("yoloe-26l-seg.pt", "live", 1.0, 1280),
    "1024x768, imgsz 1024": ("yoloe-26l-seg.pt", "live", 0.5, 1024),
    "2048x1536, imgsz 1024, metal": ("yoloe-26l-seg.pt", "metal", 1.0, 1024),
    "2048x1536, imgsz 1024, table": ("yoloe-26l-seg.pt", "table", 1.0, 1024),
}
CONF = 0.10
_models = {}


def predictor(weights: str, prompts: str, imgsz: int):
    words, to_class = PROMPTS[prompts]
    key = (weights, prompts)
    if key not in _models:
        path = Path(__file__).resolve().parent.parent / "models" / weights
        model = YOLOE(str(path) if path.exists() else weights)
        model.set_classes(words, model.get_text_pe(words))
        _models[key] = model
    model = _models[key]
    device = "cuda" if torch.cuda.is_available() else "cpu"

    def predict(crop):
        result = model.predict(crop, conf=CONF, imgsz=imgsz, agnostic_nms=True, verbose=False, device=device)[0]
        out = []
        for box in result.boxes:
            name = result.names[int(box.cls[0])]
            out.append(([float(v) for v in box.xyxy[0].tolist()], to_class.get(name, name), float(box.conf[0])))
        return out

    return predict


def main():
    recording = Path(sys.argv[1])
    names = sys.argv[2:] or list(CONFIGS)
    saved_path = recording / "zero_shot.json"
    saved = json.loads(saved_path.read_text()) if saved_path.exists() else {}
    for name in names:
        weights, prompts, scale, imgsz = CONFIGS[name]
        result = evaluate.evaluate(recording, predictor(weights, prompts, imgsz), scale)
        print(evaluate.summary(name, result), flush=True)
        saved[name] = {k: v for k, v in result.items() if k != "boxes"}
        saved_path.write_text(json.dumps(saved, indent=1))


if __name__ == "__main__":
    main()
