"""Thin wrapper around an Ultralytics YOLO model (.pt / .onnx / quantized .onnx)."""

from __future__ import annotations

import time
from pathlib import Path
from dataclasses import dataclass
from typing import Dict, List, Optional

import numpy as np


# zero-shot prompts for YOLO-World; they resolve to nav classes via configs/objects.yaml aliases
DEFAULT_PROMPTS = ["traffic cone", "barrier", "stop sign"]


@dataclass
class Detection:
    xyxy: tuple            # (x1, y1, x2, y2) pixels in the original frame
    score: float
    class_id: int
    label: str             # raw label from the model


def select_device(device: Optional[str] = None) -> str:
    """'cuda' > 'mps' > 'cpu' unless an explicit device is given."""
    if device:
        return device
    try:
        import torch

        if torch.cuda.is_available():
            return "cuda:0"
        if torch.backends.mps.is_available():
            return "mps"
    except ImportError:
        pass
    return "cpu"


class YoloDetector:
    def __init__(
        self,
        weights: str = "yolo11n.pt",
        conf: float = 0.25,
        iou: float = 0.45,
        imgsz: int = 640,
        device: Optional[str] = None,
        half: bool = False,
        prompts: Optional[List[str]] = None,
    ):
        """``prompts``: class names for open-vocabulary YOLO-World weights (zero-shot)."""
        from ultralytics import YOLO  # imported lazily so geometry code works without torch

        self.weights = str(weights)
        if "world" in Path(self.weights).name.lower():
            from ultralytics import YOLOWorld

            self.model = YOLOWorld(self.weights)
            self.model.set_classes(prompts or DEFAULT_PROMPTS)
        else:
            self.model = YOLO(self.weights, task="detect")
        self.conf, self.iou, self.imgsz, self.half = conf, iou, imgsz, half
        # ONNX models run through onnxruntime on CPU here
        self.device = "cpu" if self.weights.endswith(".onnx") else select_device(device)
        self.last_speed: Dict[str, float] = {}

    @property
    def names(self) -> Dict[int, str]:
        return self.model.names

    def __call__(self, frame_bgr: np.ndarray) -> List[Detection]:
        t0 = time.perf_counter()
        res = self.model.predict(
            frame_bgr,
            conf=self.conf,
            iou=self.iou,
            imgsz=self.imgsz,
            device=self.device,
            verbose=False,
            **({"half": True} if self.half else {}),
        )[0]
        self.last_speed = dict(res.speed)
        self.last_speed["total_wall"] = (time.perf_counter() - t0) * 1000.0
        boxes = res.boxes
        if boxes is None or len(boxes) == 0:
            return []
        xyxy = boxes.xyxy.cpu().numpy()
        conf = boxes.conf.cpu().numpy()
        cls = boxes.cls.cpu().numpy().astype(int)
        names = res.names
        return [
            Detection(tuple(float(v) for v in b), float(s), int(c), names[int(c)])
            for b, s, c in zip(xyxy, conf, cls)
        ]
