"""End-to-end perception: detect -> map to nav classes -> estimate distance -> annotate."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Union

import numpy as np

from robonav.annotate import color_for, draw_box, format_label
from robonav.camera import load_camera
from robonav.classes import ClassRegistry, ObjectPrior
from robonav.detector import Detection, YoloDetector
from robonav.distance import DistanceEstimate, GeometricDistanceEstimator


@dataclass
class NavObject:
    detection: Detection
    prior: Optional[ObjectPrior]
    distance: Optional[DistanceEstimate]

    @property
    def key(self) -> Optional[str]:
        return self.prior.key if self.prior else None

    @property
    def label(self) -> str:
        name = self.prior.display if self.prior else self.detection.label
        if self.distance is None:
            return name
        return format_label(name, self.distance.distance_m, self.distance.truncated)

    def as_dict(self) -> dict:
        return {
            "class": self.key or self.detection.label,
            "label": self.label,
            "score": round(self.detection.score, 4),
            "box_xyxy": [round(v, 1) for v in self.detection.xyxy],
            "distance": self.distance.as_dict() if self.distance else None,
        }


class NavPerception:
    def __init__(
        self,
        detector: YoloDetector,
        estimator: GeometricDistanceEstimator,
        registry: ClassRegistry,
        keep_unknown: bool = False,
    ):
        self.detector, self.estimator, self.registry = detector, estimator, registry
        self.keep_unknown = keep_unknown

    @classmethod
    def from_config(
        cls,
        weights: str,
        camera_cfg: Union[str, Path] = "configs/camera.yaml",
        objects_cfg: Union[str, Path] = "configs/objects.yaml",
        keep_unknown: bool = False,
        **detector_kwargs,
    ) -> "NavPerception":
        K, mount, noise = load_camera(camera_cfg)
        return cls(
            YoloDetector(weights, **detector_kwargs),
            GeometricDistanceEstimator(K, mount, noise),
            ClassRegistry.from_yaml(objects_cfg),
            keep_unknown=keep_unknown,
        )

    def process(self, frame_bgr: np.ndarray) -> List[NavObject]:
        h, w = frame_bgr.shape[:2]
        out: List[NavObject] = []
        for det in self.detector(frame_bgr):
            prior = self.registry.resolve(det.label)
            if prior is None and not self.keep_unknown:
                continue
            dist = self.estimator.estimate(det.xyxy, prior, (w, h)) if prior else None
            out.append(NavObject(det, prior, dist))
        out.sort(key=lambda o: o.distance.distance_m if o.distance else float("inf"))
        return out

    @staticmethod
    def annotate(frame_bgr: np.ndarray, objects: List[NavObject]) -> np.ndarray:
        img = frame_bgr.copy()
        for obj in objects:
            draw_box(img, obj.detection.xyxy, obj.label, color_for(obj.key))
        return img
