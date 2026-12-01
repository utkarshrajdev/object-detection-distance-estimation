#!/usr/bin/env python
"""Warp a frame to a bird's-eye view and plot detected objects at their metric positions.

    python scripts/bev_demo.py --image assets/street.jpg --weights yolo11n.pt --out results/bev
"""

import argparse
from pathlib import Path

import cv2
import numpy as np

from robonav.annotate import color_for
from dataclasses import replace

from robonav.camera import load_camera, pitch_from_horizon
from robonav.geometry.bev import BEVConfig, draw_bev_grid, draw_bev_points, warp_to_bev
from robonav.pipeline import NavPerception


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--image", required=True)
    ap.add_argument("--weights", default="yolo11n.pt")
    ap.add_argument("--camera", default="configs/camera.yaml")
    ap.add_argument("--x-range", type=float, nargs=2, default=(-10, 10))
    ap.add_argument("--z-range", type=float, nargs=2, default=(2, 40))
    ap.add_argument("--ppm", type=float, default=15.0, help="BEV pixels per metre")
    ap.add_argument("--horizon", type=float, default=None,
                    help="image row of the horizon (pixels in the input frame); overrides the config pitch")
    ap.add_argument("--out", default="results/bev")
    a = ap.parse_args()

    frame = cv2.imread(a.image)
    K, mount, _ = load_camera(a.camera)
    cfg = BEVConfig(tuple(a.x_range), tuple(a.z_range), a.ppm)

    nav = NavPerception.from_config(a.weights, a.camera)
    if a.horizon is not None:
        Ks = K.scaled_to(frame.shape[1], frame.shape[0])
        mount = replace(mount, pitch_deg=pitch_from_horizon(a.horizon, Ks))
        nav.estimator.mount = mount
        print(f"pitch from horizon: {mount.pitch_deg:+.2f} deg")
    objs = nav.process(frame)
    bev = warp_to_bev(frame, K, mount, cfg)
    draw_bev_grid(bev, cfg)
    draw_bev_points(bev, cfg, [(o.distance.lateral_m, o.distance.depth_m, o.label, color_for(o.key))
                               for o in objs if o.distance])

    vis = nav.annotate(frame, objs)
    scale = vis.shape[0] / bev.shape[0]
    bev_r = cv2.resize(bev, (int(bev.shape[1] * scale), vis.shape[0]))
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out / f"{Path(a.image).stem}_bev.jpg"), np.hstack([vis, bev_r]))
    print("saved", out / f"{Path(a.image).stem}_bev.jpg")


if __name__ == "__main__":
    main()
