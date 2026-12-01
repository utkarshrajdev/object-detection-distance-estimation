#!/usr/bin/env python
"""Calibrate camera intrinsics from chessboard photos and write configs/camera.yaml.

    python scripts/calibrate_camera.py --images calib/*.jpg --board 9 6 --square 0.025 \
        --height 0.35 --pitch 5 --out configs/camera.yaml
"""

import argparse
import glob

import cv2
import numpy as np
import yaml


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--images", nargs="+", required=True)
    ap.add_argument("--board", type=int, nargs=2, default=(9, 6), help="inner corners (cols rows)")
    ap.add_argument("--square", type=float, default=0.025, help="square size in metres")
    ap.add_argument("--height", type=float, required=True, help="camera height above ground (m)")
    ap.add_argument("--pitch", type=float, default=0.0, help="downward tilt (deg)")
    ap.add_argument("--out", default="configs/camera.yaml")
    a = ap.parse_args()

    cols, rows = a.board
    objp = np.zeros((cols * rows, 3), np.float32)
    objp[:, :2] = np.mgrid[0:cols, 0:rows].T.reshape(-1, 2) * a.square
    obj_pts, img_pts, size = [], [], None
    files = [f for pat in a.images for f in glob.glob(pat)]
    for f in files:
        gray = cv2.imread(f, cv2.IMREAD_GRAYSCALE)
        if gray is None:
            continue
        size = gray.shape[::-1]
        ok, corners = cv2.findChessboardCorners(gray, (cols, rows))
        if ok:
            corners = cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1),
                                       (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 1e-3))
            obj_pts.append(objp)
            img_pts.append(corners)
    if len(obj_pts) < 5:
        raise SystemExit(f"only {len(obj_pts)} usable images; need >= 5")
    rms, K, dist, _, _ = cv2.calibrateCamera(obj_pts, img_pts, size, None, None)
    cfg = {
        "image_size": list(size),
        "intrinsics": {"fx": float(K[0, 0]), "fy": float(K[1, 1]), "cx": float(K[0, 2]), "cy": float(K[1, 2])},
        "distortion": [float(x) for x in dist.ravel()],
        "mount": {"height_m": a.height, "pitch_deg": a.pitch},
        "noise": {"box_px": 2.0, "pitch_deg": 1.0},
        "calibration_rms_px": float(rms),
    }
    with open(a.out, "w") as fh:
        yaml.safe_dump(cfg, fh, sort_keys=False)
    print(f"RMS reprojection error {rms:.3f}px from {len(obj_pts)} images -> {a.out}")


if __name__ == "__main__":
    main()
