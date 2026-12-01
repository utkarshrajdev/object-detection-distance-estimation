"""Pinhole camera model: intrinsics, mounting pose and config loading."""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Tuple, Union

import numpy as np
import yaml


@dataclass(frozen=True)
class CameraIntrinsics:
    """Pinhole intrinsics (pixels) valid for an image of ``width`` x ``height``."""

    fx: float
    fy: float
    cx: float
    cy: float
    width: int
    height: int

    @classmethod
    def from_fov(cls, width: int, height: int, hfov_deg: float, vfov_deg: float | None = None) -> "CameraIntrinsics":
        """Build intrinsics from a field of view, assuming a centred principal point.

        f = (W / 2) / tan(HFOV / 2). If ``vfov_deg`` is omitted pixels are assumed square.
        """
        fx = (width / 2.0) / math.tan(math.radians(hfov_deg) / 2.0)
        fy = fx if vfov_deg is None else (height / 2.0) / math.tan(math.radians(vfov_deg) / 2.0)
        return cls(fx, fy, width / 2.0, height / 2.0, int(width), int(height))

    def scaled_to(self, width: int, height: int) -> "CameraIntrinsics":
        """Intrinsics for the same camera when frames are resized to ``width`` x ``height``."""
        if width == self.width and height == self.height:
            return self
        sx, sy = width / self.width, height / self.height
        return CameraIntrinsics(self.fx * sx, self.fy * sy, self.cx * sx, self.cy * sy, int(width), int(height))

    @property
    def K(self) -> np.ndarray:
        return np.array([[self.fx, 0.0, self.cx], [0.0, self.fy, self.cy], [0.0, 0.0, 1.0]])

    @property
    def hfov_deg(self) -> float:
        return math.degrees(2.0 * math.atan(self.width / (2.0 * self.fx)))


@dataclass(frozen=True)
class CameraMount:
    """Extrinsics relative to a flat ground plane."""

    height_m: float = 1.0
    pitch_deg: float = 0.0  # positive: tilted down

    @property
    def pitch_rad(self) -> float:
        return math.radians(self.pitch_deg)


@dataclass(frozen=True)
class MeasurementNoise:
    box_px: float = 2.0
    pitch_deg: float = 1.0


def load_camera(path: Union[str, Path]) -> Tuple[CameraIntrinsics, CameraMount, MeasurementNoise]:
    """Load ``configs/camera.yaml``-style files."""
    cfg = yaml.safe_load(Path(path).read_text())
    w, h = cfg["image_size"]
    intr = cfg.get("intrinsics", {})
    if "fx" in intr:
        K = CameraIntrinsics(
            float(intr["fx"]),
            float(intr.get("fy", intr["fx"])),
            float(intr.get("cx", w / 2.0)),
            float(intr.get("cy", h / 2.0)),
            int(w),
            int(h),
        )
    elif "hfov_deg" in intr:
        K = CameraIntrinsics.from_fov(w, h, float(intr["hfov_deg"]), intr.get("vfov_deg"))
    else:
        raise ValueError(f"{path}: intrinsics need fx/fy/cx/cy or hfov_deg")
    mount = CameraMount(**cfg.get("mount", {}))
    noise = MeasurementNoise(**cfg.get("noise", {}))
    return K, mount, noise


def pitch_from_horizon(horizon_v: float, K: CameraIntrinsics) -> float:
    """Camera pitch (deg, + = down) from the image row of the horizon / vanishing point.

    The horizon is where rays parallel to the ground project: a ray at angle -pitch from
    the optical axis, i.e. v_h = cy - fy * tan(pitch)  =>  pitch = atan((cy - v_h) / fy).
    """
    return math.degrees(math.atan2(K.cy - horizon_v, K.fy))
