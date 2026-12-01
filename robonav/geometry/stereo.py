"""Stereo: disparity -> depth (Z = f B / d) and its error model.

For a rectified pair the epipolar lines are horizontal image rows, so the match of
pixel (u, v) in the left image is (u - d, v) in the right one. Similar triangles
give Z = f * B / d; differentiating, sigma_Z = Z^2 / (f B) * sigma_d, i.e. depth error
grows quadratically with range. See docs/GEOMETRY.md for the derivation.
"""

from __future__ import annotations

import cv2
import numpy as np


def depth_from_disparity(disparity_px, focal_px: float, baseline_m: float, min_disp: float = 0.1):
    d = np.asarray(disparity_px, dtype=np.float64)
    with np.errstate(divide="ignore"):
        z = focal_px * baseline_m / d
    return np.where(d > min_disp, z, np.inf)


def depth_sigma(depth_m, focal_px: float, baseline_m: float, disparity_sigma_px: float = 0.25):
    z = np.asarray(depth_m, dtype=np.float64)
    return z * z / (focal_px * baseline_m) * disparity_sigma_px


def compute_disparity(left_gray: np.ndarray, right_gray: np.ndarray, num_disp: int = 128, block: int = 5) -> np.ndarray:
    """Semi-global block matching on a rectified pair; returns float disparity in pixels."""
    sgbm = cv2.StereoSGBM_create(
        minDisparity=0,
        numDisparities=num_disp,
        blockSize=block,
        P1=8 * block * block,
        P2=32 * block * block,
        uniquenessRatio=10,
        speckleWindowSize=100,
        speckleRange=2,
        mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY,
    )
    return sgbm.compute(left_gray, right_gray).astype(np.float32) / 16.0


def box_depth(disparity: np.ndarray, xyxy, focal_px: float, baseline_m: float) -> float:
    """Robust (median) depth inside a detection box."""
    x1, y1, x2, y2 = (int(v) for v in xyxy)
    patch = disparity[max(y1, 0):y2, max(x1, 0):x2]
    valid = patch[patch > 0.5]
    if valid.size == 0:
        return float("inf")
    return float(depth_from_disparity(np.median(valid), focal_px, baseline_m))
