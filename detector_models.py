"""The detector model folder: finished models are pushed into models/<name>/ and the touchscreen's admin
mode picks which one live.py runs. Stdlib only (kiosk.py runs it with system python3).

A model is a folder in MODELS_DIR in Roboflow's torch package layout (what the RF-DETR weights endpoint
gives, AGENTS.md "Roboflow RF-DETR"):
  weights.pth            RF-DETR checkpoint
  model_type.json        {"model_type": "rfdetr-seg-nano"} etc., see CLASSES
  class_names.txt        one class per line; lines starting with "background_class" are dropped
  inference_config.json  optional: network_input.training_input_size.height = the model's resolution
  robot.json             optional, ours: {"rotate": 0|90|180|270, "confidence": 0.3, "sam": true}
                         rotate = clockwise quarter turns (degrees) of the crop before the model, for
                         models trained on pictures turned against today's camera (outlines are turned
                         back); confidence = the starting threshold; sam = outline a box model's boxes
                         with SAM2 (default true; seg models outline themselves).
Folders without weights.pth and model_type.json, and names starting with "." or ending in ".partial"
or ".tmp", are not listed, so a push can copy into NAME.partial and rename it when complete.
The chosen model's folder name is in SELECTED (selected_model.txt); DEFAULT_MODEL without it.
"""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
MODELS_DIR = ROOT / "models"
SELECTED = ROOT / "selected_model.txt"
DEFAULT_MODEL = "segmentation-m6ocb-1-rfdetr-seg-nano-t1"
# model_type.json's model_type -> rfdetr class name (rfdetr 1.12)
CLASSES = {
    "rfdetr-nano": "RFDETRNano", "rfdetr-small": "RFDETRSmall", "rfdetr-base": "RFDETRBase",
    "rfdetr-medium": "RFDETRMedium", "rfdetr-large": "RFDETRLarge",
    "rfdetr-seg-nano": "RFDETRSegNano", "rfdetr-seg-small": "RFDETRSegSmall",
    "rfdetr-seg-medium": "RFDETRSegMedium", "rfdetr-seg-large": "RFDETRSegLarge",
    "rfdetr-seg-xlarge": "RFDETRSegXLarge", "rfdetr-seg-2xlarge": "RFDETRSeg2XLarge",
    "rfdetr-seg-preview": "RFDETRSegPreview",
}
DEFAULT_CONFIDENCE = {True: 0.24, False: 0.40}   # seg / box models, as live.py's --detector seg / rfdetr
SKIP_SUFFIXES = (".partial", ".tmp")
PREPROCESS_MODES = ("stretch", "letterbox", "tile2x1")
DEFAULT_PAD = 114
DEFAULT_OVERLAP = 0.12


def normalize_preprocess(cfg) -> dict:
    """Validate and normalize robot.json preprocess block (stretch | letterbox | tile2x1)."""
    if cfg is None or cfg == "":
        return {"mode": "stretch"}
    if isinstance(cfg, str):
        cfg = {"mode": cfg}
    if not isinstance(cfg, dict):
        raise ValueError(f"preprocess must be a dict, got {type(cfg).__name__}")
    mode = str(cfg.get("mode") or "stretch").lower()
    if mode not in PREPROCESS_MODES:
        raise ValueError(f"unknown preprocess mode {mode!r}")
    if mode == "stretch":
        return {"mode": "stretch"}
    if mode == "letterbox":
        pad = int(cfg.get("pad_value", DEFAULT_PAD))
        if not 0 <= pad <= 255:
            raise ValueError("preprocess pad_value must be 0-255")
        return {"mode": "letterbox", "pad_value": pad}
    overlap = float(cfg.get("overlap", DEFAULT_OVERLAP))
    if not 0.0 <= overlap <= 0.4:
        raise ValueError("preprocess overlap must be 0.0-0.4")
    return {"mode": "tile2x1", "overlap": round(overlap, 4)}


OPTIMIZE_DTYPES = ("float16", "bfloat16", "float32")
OPTIMIZE_BACKENDS = (None, "cudagraph", "torchscript", "inductor")


def normalize_optimize(cfg) -> dict | None:
    """Validate robot.json's optional optimize block for RFDETR.inference() (None = eager PyTorch)."""
    if cfg is None or cfg is False:
        return None
    if cfg is True:
        return {"dtype": "float16", "compile": True, "backend": None}
    if not isinstance(cfg, dict):
        raise ValueError(f"optimize must be a bool or dict, got {type(cfg).__name__}")
    dtype = str(cfg.get("dtype") or "float16").lower()
    if dtype not in OPTIMIZE_DTYPES:
        raise ValueError(f"optimize dtype must be one of {', '.join(OPTIMIZE_DTYPES)} (got {dtype!r})")
    backend = cfg.get("backend")
    if backend is not None:
        backend = str(backend).lower()
    if backend not in OPTIMIZE_BACKENDS:
        raise ValueError(f"unknown optimize backend {backend!r}")
    return {"dtype": dtype, "compile": bool(cfg.get("compile", True)), "backend": backend}


def read(folder: Path) -> dict:
    """The model in `folder`: name, path, model_type, cls (rfdetr class name), seg, classes,
    resolution (None = the class default), rotate, confidence, sam. ValueError when it isn't usable."""
    folder = Path(folder)
    if not (folder / "weights.pth").is_file() or not (folder / "model_type.json").is_file():
        raise ValueError(f"{folder.name}: needs weights.pth and model_type.json")
    model_type = json.loads((folder / "model_type.json").read_text())["model_type"]
    if model_type not in CLASSES:
        raise ValueError(f"{folder.name}: unknown model_type {model_type!r}")
    names_file = folder / "class_names.txt"
    classes = [n for n in names_file.read_text().split("\n") if n and not n.startswith("background_class")] \
        if names_file.exists() else []
    resolution = None
    try:
        resolution = int(json.loads((folder / "inference_config.json").read_text())
                         ["network_input"]["training_input_size"]["height"])
    except (OSError, KeyError, TypeError, ValueError):
        pass
    robot = json.loads((folder / "robot.json").read_text()) if (folder / "robot.json").exists() else {}
    seg = model_type.startswith("rfdetr-seg")
    rotate = int(robot.get("rotate", 0)) % 360
    if rotate % 90:
        raise ValueError(f"{folder.name}: robot.json rotate must be a multiple of 90")
    return {
        "name": folder.name, "path": str(folder), "model_type": model_type, "cls": CLASSES[model_type],
        "seg": seg, "classes": classes or ["object"], "resolution": resolution, "rotate": rotate,
        "confidence": float(robot.get("confidence", DEFAULT_CONFIDENCE[seg])),
        "sam": bool(robot.get("sam", True)) and not seg,
        "preprocess": normalize_preprocess(robot.get("preprocess")),
        "optimize": normalize_optimize(robot.get("optimize")),
        "modified": (folder / "weights.pth").stat().st_mtime,
    }


def list_models(models_dir: Path | None = None) -> list[dict]:
    """Every usable model in models_dir (default MODELS_DIR), newest first."""
    out = []
    for folder in (models_dir or MODELS_DIR).iterdir() if (models_dir or MODELS_DIR).is_dir() else []:
        if not folder.is_dir() or folder.name.startswith(".") or folder.name.endswith(SKIP_SUFFIXES):
            continue
        try:
            out.append(read(folder))
        except (ValueError, OSError, KeyError, json.JSONDecodeError):
            continue
    return sorted(out, key=lambda m: -m["modified"])


def selected(selected_file: Path | None = None) -> str:
    """The chosen model's folder name (DEFAULT_MODEL when none was chosen)."""
    f = selected_file or SELECTED
    name = f.read_text().strip() if f.exists() else ""
    return name or DEFAULT_MODEL


def select(name: str, models_dir: Path | None = None, selected_file: Path | None = None) -> dict:
    """Remember `name` as the model live.py runs; returns its read() dict. ValueError if it isn't usable."""
    if not name or "/" in name or name.startswith("."):
        raise ValueError(f"bad model name {name!r}")
    model = read((models_dir or MODELS_DIR) / name)
    (selected_file or SELECTED).write_text(name + "\n")
    return model
