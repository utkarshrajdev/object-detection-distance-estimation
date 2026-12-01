"""Geometric (monocular) distance estimation.

Three independent cues are computed per bounding box and fused by inverse-variance
weighting. Derivations are in ``docs/GEOMETRY.md``.

1. Height cue (pinhole similar triangles)      Z = fy * H_real / h_px
2. Width cue                                    Z = fx * W_real / w_px
3. Ground-plane cue (box bottom touches floor)  Z = h_cam / tan(pitch + atan((v_bottom - cy) / fy))

Coordinate convention (camera frame): x right, y down, z forward (optical axis).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, Optional, Sequence, Tuple

from robonav.camera import CameraIntrinsics, CameraMount, MeasurementNoise
from robonav.classes import ObjectPrior

Box = Sequence[float]  # x1, y1, x2, y2 in pixels


@dataclass
class Cue:
    depth_m: float
    sigma_m: float


@dataclass
class DistanceEstimate:
    distance_m: float          # Euclidean range on the ground plane: hypot(lateral, depth)
    depth_m: float             # forward distance along the optical axis
    lateral_m: float           # signed sideways offset (+ right)
    sigma_m: float             # 1-sigma uncertainty of depth_m
    method: str                # which cues contributed, e.g. "height+ground"
    cues: Dict[str, Cue] = field(default_factory=dict)
    truncated: bool = False    # box touches the image border -> estimate is a bound

    def as_dict(self) -> dict:
        return {
            "distance_m": round(self.distance_m, 3),
            "depth_m": round(self.depth_m, 3),
            "lateral_m": round(self.lateral_m, 3),
            "sigma_m": round(self.sigma_m, 3),
            "method": self.method,
            "truncated": self.truncated,
            "cues": {k: {"depth_m": round(c.depth_m, 3), "sigma_m": round(c.sigma_m, 3)} for k, c in self.cues.items()},
        }


# --------------------------------------------------------------------------- cues
def depth_from_size(focal_px: float, real_size_m: float, size_px: float) -> float:
    """Similar triangles: an object of size S at depth Z spans s = f*S/Z pixels."""
    if size_px <= 0:
        raise ValueError("size_px must be positive")
    return focal_px * real_size_m / size_px


def depth_from_ground_contact(v_px: float, K: CameraIntrinsics, mount: CameraMount) -> Optional[float]:
    """Forward ground distance of the pixel row ``v_px`` assuming it lies on a flat floor.

    The ray through row v makes angle alpha = atan((v - cy)/fy) with the optical axis,
    hence beta = pitch + alpha with the horizontal; it hits the floor at Z = h / tan(beta).
    Returns None for rows at/above the horizon (ray never hits the ground).
    """
    beta = mount.pitch_rad + math.atan2(v_px - K.cy, K.fy)
    if beta <= math.radians(0.25):
        return None
    return mount.height_m / math.tan(beta)


def size_cue_sigma(depth: float, size_px: float, box_px: float, size_rel_std: float) -> float:
    """sigma_Z / Z = sqrt((sigma_px / s_px)^2 + (sigma_S / S)^2)."""
    return depth * math.hypot(box_px / max(size_px, 1e-6), size_rel_std)


def ground_cue_sigma(depth: float, K: CameraIntrinsics, mount: CameraMount, noise: MeasurementNoise) -> float:
    """dZ/dbeta = -(h^2 + Z^2)/h ; dbeta = sqrt((sigma_px/fy)^2 + sigma_pitch^2)."""
    h = mount.height_m
    dbeta = math.hypot(noise.box_px / K.fy, math.radians(noise.pitch_deg))
    return (h * h + depth * depth) / h * dbeta


# ------------------------------------------------------------------- estimator
class GeometricDistanceEstimator:
    """Fuses size- and ground-plane-based monocular depth cues for a detected box."""

    def __init__(
        self,
        intrinsics: CameraIntrinsics,
        mount: CameraMount | None = None,
        noise: MeasurementNoise | None = None,
        border_margin_px: float = 2.0,
    ):
        self.intrinsics = intrinsics
        self.mount = mount or CameraMount()
        self.noise = noise or MeasurementNoise()
        self.border_margin_px = border_margin_px

    def estimate(self, box: Box, prior: ObjectPrior, image_size: Tuple[int, int]) -> Optional[DistanceEstimate]:
        """Estimate distance for ``box`` (x1, y1, x2, y2) in an image of ``image_size`` = (W, H)."""
        W, H = image_size
        K = self.intrinsics.scaled_to(W, H)
        x1, y1, x2, y2 = (float(v) for v in box)
        w_px, h_px = x2 - x1, y2 - y1
        if w_px <= 1 or h_px <= 1:
            return None

        m = self.border_margin_px
        cut_top, cut_bottom = y1 <= m, y2 >= H - 1 - m
        cut_left, cut_right = x1 <= m, x2 >= W - 1 - m

        cues: Dict[str, Cue] = {}
        if prior.height_m and not (cut_top or cut_bottom):
            z = depth_from_size(K.fy, prior.height_m, h_px)
            cues["height"] = Cue(z, size_cue_sigma(z, h_px, self.noise.box_px, prior.size_rel_std))
        if prior.width_m and not (cut_left or cut_right):
            z = depth_from_size(K.fx, prior.width_m, w_px)
            # width of cones/signs changes with viewing angle -> slightly less trusted
            cues["width"] = Cue(z, 1.25 * size_cue_sigma(z, w_px, self.noise.box_px, prior.size_rel_std))
        if prior.on_ground and not cut_bottom:
            z = depth_from_ground_contact(y2, K, self.mount)
            if z is not None:
                cues["ground"] = Cue(z, ground_cue_sigma(z, K, self.mount, self.noise))

        truncated = False
        if not cues:
            # Only a partial view: the visible extent under-measures the object, so the
            # size cue over-estimates depth -> report it as an upper bound.
            size_px, focal, real = (h_px, K.fy, prior.height_m) if prior.height_m else (w_px, K.fx, prior.width_m)
            if not real:
                return None
            z = depth_from_size(focal, real, size_px)
            cues["height*" if prior.height_m else "width*"] = Cue(z, size_cue_sigma(z, size_px, self.noise.box_px, 0.5))
            truncated = True

        weights = {k: 1.0 / (c.sigma_m ** 2) for k, c in cues.items()}
        wsum = sum(weights.values())
        depth = sum(weights[k] * c.depth_m for k, c in cues.items()) / wsum
        sigma = math.sqrt(1.0 / wsum)

        u_c = 0.5 * (x1 + x2)
        lateral = (u_c - K.cx) * depth / K.fx
        return DistanceEstimate(
            distance_m=math.hypot(lateral, depth),
            depth_m=depth,
            lateral_m=lateral,
            sigma_m=sigma,
            method="+".join(cues),
            cues=cues,
            truncated=truncated,
        )
