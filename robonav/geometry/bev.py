"""Bird's-eye view via the ground-plane homography (inverse perspective mapping).

A ground point (X right, Z forward, on the floor h metres below the camera) projects as

    s [u v 1]^T = K * R_pitch * [X, h, Z]^T = K * R_pitch * A * [X Z 1]^T,
    A = [[1,0,0],[0,0,h],[0,1,0]]

so H_ground->image = K R A is a 3x3 homography and its inverse maps pixels back to
metric ground coordinates. No manual point picking is needed once K, h and pitch are
known; ``homography_from_points`` covers the 4-point-correspondence alternative.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Iterable, Sequence, Tuple

import cv2
import numpy as np

from robonav.camera import CameraIntrinsics, CameraMount


def pitch_rotation(pitch_rad: float) -> np.ndarray:
    """Level (vehicle) frame -> camera frame for a camera tilted down by ``pitch``."""
    c, s = math.cos(pitch_rad), math.sin(pitch_rad)
    return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]])


def ground_to_image_homography(K: CameraIntrinsics, mount: CameraMount) -> np.ndarray:
    A = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, mount.height_m], [0.0, 1.0, 0.0]])
    return K.K @ pitch_rotation(mount.pitch_rad) @ A


def image_to_ground(points_uv: np.ndarray, K: CameraIntrinsics, mount: CameraMount) -> np.ndarray:
    """Pixels (N,2) -> ground (N,2) as (X lateral, Z forward) in metres."""
    Hinv = np.linalg.inv(ground_to_image_homography(K, mount))
    pts = cv2.perspectiveTransform(np.asarray(points_uv, np.float64).reshape(-1, 1, 2), Hinv)
    return pts.reshape(-1, 2)


def homography_from_points(image_pts: Sequence[Tuple[float, float]], ground_pts: Sequence[Tuple[float, float]]) -> np.ndarray:
    """Image->ground homography from >= 4 known correspondences (e.g. a measured rectangle)."""
    H, _ = cv2.findHomography(np.float64(image_pts), np.float64(ground_pts))
    return H


@dataclass
class BEVConfig:
    x_range: Tuple[float, float] = (-10.0, 10.0)  # metres, lateral
    z_range: Tuple[float, float] = (1.0, 30.0)    # metres, forward
    px_per_m: float = 20.0

    @property
    def size(self) -> Tuple[int, int]:
        return (int((self.x_range[1] - self.x_range[0]) * self.px_per_m),
                int((self.z_range[1] - self.z_range[0]) * self.px_per_m))

    def ground_from_bev(self) -> np.ndarray:
        p = self.px_per_m
        return np.array([[1 / p, 0, self.x_range[0]], [0, -1 / p, self.z_range[1]], [0, 0, 1]])

    def to_bev_px(self, X: float, Z: float) -> Tuple[int, int]:
        return (int((X - self.x_range[0]) * self.px_per_m), int((self.z_range[1] - Z) * self.px_per_m))


def warp_to_bev(image: np.ndarray, K: CameraIntrinsics, mount: CameraMount, cfg: BEVConfig = BEVConfig()) -> np.ndarray:
    h, w = image.shape[:2]
    K = K.scaled_to(w, h)
    H_bev_to_img = ground_to_image_homography(K, mount) @ cfg.ground_from_bev()
    return cv2.warpPerspective(image, np.linalg.inv(H_bev_to_img), cfg.size, flags=cv2.INTER_LINEAR)


def draw_bev_grid(bev: np.ndarray, cfg: BEVConfig, step_m: float = 5.0) -> None:
    W, H = cfg.size
    z = math.ceil(cfg.z_range[0] / step_m) * step_m
    while z <= cfg.z_range[1]:
        _, y = cfg.to_bev_px(0, z)
        cv2.line(bev, (0, y), (W, y), (90, 90, 90), 1)
        cv2.putText(bev, f"{z:.0f}m", (4, y - 3), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (230, 230, 230), 1, cv2.LINE_AA)
        z += step_m
    x0, _ = cfg.to_bev_px(0, 0)
    cv2.line(bev, (x0, 0), (x0, H), (90, 90, 90), 1)


def draw_bev_points(bev: np.ndarray, cfg: BEVConfig, items: Iterable[Tuple[float, float, str, tuple]]) -> None:
    """items: (X, Z, text, bgr)."""
    for X, Z, text, color in items:
        u, v = cfg.to_bev_px(X, Z)
        cv2.circle(bev, (u, v), 6, color, -1, cv2.LINE_AA)
        cv2.putText(bev, text, (u + 8, v + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
