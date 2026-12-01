#!/usr/bin/env python
"""Turn a still photo into a short 'driving towards it' clip (progressive zoom + sway).

Useful to exercise the optical-flow tracker without a dataset video:
    python scripts/make_synthetic_approach.py --image assets/cones_roadside.jpg --out results/approach.mp4
"""

import argparse
import math

import cv2


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--image", required=True)
    ap.add_argument("--out", default="results/approach.mp4")
    ap.add_argument("--frames", type=int, default=90)
    ap.add_argument("--max-zoom", type=float, default=1.8)
    ap.add_argument("--fps", type=float, default=30)
    a = ap.parse_args()

    img = cv2.imread(a.image)
    h, w = img.shape[:2]
    out = cv2.VideoWriter(a.out, cv2.VideoWriter_fourcc(*"mp4v"), a.fps, (w, h))
    for i in range(a.frames):
        t = i / max(a.frames - 1, 1)
        z = 1.0 + (a.max_zoom - 1.0) * t
        cw, ch = w / z, h / z
        cx = w / 2 + 0.04 * w * math.sin(2 * math.pi * t)  # gentle lateral sway
        cy = h / 2 + 0.05 * h * t                           # focus moves towards the road
        x0 = int(min(max(cx - cw / 2, 0), w - cw))
        y0 = int(min(max(cy - ch / 2, 0), h - ch))
        out.write(cv2.resize(img[y0:y0 + int(ch), x0:x0 + int(cw)], (w, h), interpolation=cv2.INTER_LINEAR))
    out.release()
    print("wrote", a.out)


if __name__ == "__main__":
    main()
