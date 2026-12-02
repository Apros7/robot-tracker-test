"""Native TensorRT 10.x FP16 runner for RF-DETR segmentation models (uses PyTorch CUDA tensors, no pycuda)."""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import torch
import tensorrt as trt

IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406], dtype=torch.float32).view(1, 3, 1, 1)
IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225], dtype=torch.float32).view(1, 3, 1, 1)


class TrtRFDETRSeg:
    """Runs a compiled TensorRT FP16 engine exported from RFDETRSegNano/Small/Medium."""

    def __init__(self, engine_path: str | Path, num_classes: int = 1, resolution: int = 768):
        self.engine_path = Path(engine_path)
        self.num_classes = int(num_classes)
        self.resolution = int(resolution)

        logger = trt.Logger(trt.Logger.WARNING)
        runtime = trt.Runtime(logger)
        self.engine = runtime.deserialize_cuda_engine(self.engine_path.read_bytes())
        if self.engine is None:
            raise RuntimeError(f"Failed to deserialize TensorRT engine: {self.engine_path}")
        self.context = self.engine.create_execution_context()

        self.tensors: dict[str, torch.Tensor] = {}
        dtype_map = {
            trt.float32: torch.float32,
            trt.float16: torch.float16,
            trt.int32: torch.int32,
            trt.int64: torch.int64,
            trt.bool: torch.bool,
        }
        for i in range(self.engine.num_io_tensors):
            name = self.engine.get_tensor_name(i)
            shape = tuple(self.engine.get_tensor_shape(name))
            dt = dtype_map[self.engine.get_tensor_dtype(name)]
            buf = torch.empty(shape, dtype=dt, device="cuda")
            self.tensors[name] = buf
            self.context.set_tensor_address(name, int(buf.data_ptr()))

        self.input_name = next(
            self.engine.get_tensor_name(i)
            for i in range(self.engine.num_io_tensors)
            if self.engine.get_tensor_mode(self.engine.get_tensor_name(i)) == trt.TensorIOMode.INPUT
        )
        self.in_h, self.in_w = int(self.tensors[self.input_name].shape[2]), int(self.tensors[self.input_name].shape[3])
        self.mean = IMAGENET_MEAN.to("cuda")
        self.std = IMAGENET_STD.to("cuda")
        self.stream = torch.cuda.Stream()

    def predict_raw(self, rgb: np.ndarray, threshold: float) -> list[dict]:
        """Run TRT FP16 inference on an RGB HxWx3 uint8 array; returns list of {xyxy, score, class_id, mask}
        matching live.py's run_rfdetr_preprocessed() contract (masks sized to HxW or mask_h x mask_w scaled)."""
        h, w = rgb.shape[:2]
        resized = cv2.resize(rgb, (self.in_w, self.in_h), interpolation=cv2.INTER_LINEAR)
        with torch.cuda.stream(self.stream):
            t_in = torch.from_numpy(resized).to("cuda", non_blocking=True)
            x = t_in.permute(2, 0, 1).unsqueeze(0).to(torch.float32).div_(255.0)
            x.sub_(self.mean).div_(self.std)
            in_buf = self.tensors[self.input_name]
            if x.dtype != in_buf.dtype:
                x = x.to(in_buf.dtype)
            in_buf.copy_(x)
            self.context.execute_async_v3(self.stream.cuda_stream)

            # Decode logits/boxes on GPU, copy ONLY surviving detections to CPU!
            logits = self.tensors["labels"][0].float()   # (Q, C)
            boxes = self.tensors["dets"][0].float()      # (Q, 4) cx, cy, bw, bh in [0, 1]
            masks = self.tensors["masks"][0].float()     # (Q, mh, mw)

            # RF-DETR uses sigmoid over class slots (same as PostProcess in rfdetr/models/lwdetr.py)
            probs = torch.sigmoid(logits)
            scores, cls_ids = probs.max(dim=-1)
            keep = scores >= float(threshold)
            idx = torch.nonzero(keep, as_tuple=False).squeeze(-1)
            if idx.numel() == 0:
                self.stream.synchronize()
                return []

            sel_scores = scores[idx]
            order = torch.argsort(sel_scores, descending=True)
            idx = idx[order]
            sel_scores = sel_scores[order].cpu().numpy()
            sel_cls = cls_ids[idx].cpu().numpy()
            sel_boxes = boxes[idx].cpu().numpy()
            # Upsample ONLY the kept masks on GPU to (h, w) via bilinear -> > 0.0 (fast, exact match to rfdetr!)
            sel_masks = torch.nn.functional.interpolate(
                masks[idx].unsqueeze(1), size=(h, w), mode="bilinear", align_corners=False
            ).squeeze(1) > 0.0
            sel_masks_np = sel_masks.cpu().numpy()
        self.stream.synchronize()

        out = []
        for s, c, (cx, cy, bw, bh), m in zip(sel_scores, sel_cls, sel_boxes, sel_masks_np):
            # RF-DETR class_id mapping: num_classes=1 models have 2 logits (slot 0=bg or slot 1=obj; keep raw id)
            x1 = float((cx - 0.5 * bw) * w)
            y1 = float((cy - 0.5 * bh) * h)
            x2 = float((cx + 0.5 * bw) * w)
            y2 = float((cy + 0.5 * bh) * h)
            out.append({
                "xyxy": (x1, y1, x2, y2),
                "score": float(s),
                "class_id": int(c),
                "mask": m,
            })
        return out
