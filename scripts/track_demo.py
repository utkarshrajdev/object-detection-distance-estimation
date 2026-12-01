#!/usr/bin/env python
"""Track cones (and other nav objects) through a video with Lucas-Kanade optical flow.

The detector runs every --detect-every frames; frames in between are bridged by flow,
which cuts detector compute by that factor on an edge device. Each track shows its
ID, distance, flow trail and approach speed (from the change in estimated distance).

    python scripts/track_demo.py --video cones.mp4 --weights runs/nav/train/weights/best.pt --detect-every 3
"""

import argparse
import time
from pathlib import Path

import cv2
import numpy as np

from robonav.annotate import color_for, draw_box, draw_hud
from robonav.pipeline import NavPerception
from robonav.tracking.flow_tracker import FlowTracker


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--video", required=True)
    ap.add_argument("--weights", default="yolo11n.pt")
    ap.add_argument("--camera", default="configs/camera.yaml")
    ap.add_argument("--detect-every", type=int, default=3)
    ap.add_argument("--out", default="results/track")
    a = ap.parse_args()

    nav = NavPerception.from_config(a.weights, a.camera)
    tracker = FlowTracker()
    cap = cv2.VideoCapture(a.video)
    fps_in = cap.get(cv2.CAP_PROP_FPS) or 30
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    writer, n, t0 = None, 0, time.perf_counter()
    dist_hist = {}

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        h, w = frame.shape[:2]
        dets = None
        if n % a.detect_every == 0:
            dets = [(o.detection.xyxy, o.key, o) for o in nav.process(frame)]
        tracks = tracker.update(frame, dets)

        vis = frame.copy()
        for t in tracks:
            obj = t.payload
            est = nav.estimator.estimate(t.box, obj.prior, (w, h)) if obj and obj.prior else None
            text = f"#{t.id} {obj.prior.display if obj and obj.prior else t.key}"
            if est:
                hist = dist_hist.setdefault(t.id, [])
                hist.append(est.distance_m)
                text += f", {est.distance_m:.1f}m"
                if len(hist) >= 10:
                    v = (hist[-10] - hist[-1]) / (9 / fps_in)  # m/s, positive = approaching
                    text += f" ({v:+.1f}m/s)"
            col = color_for(t.key)
            draw_box(vis, t.box, text, col)
            if len(t.history) > 1:
                cv2.polylines(vis, [np.int32(t.history)], False, col, 2, cv2.LINE_AA)
            if t.points is not None:
                for p in t.points.reshape(-1, 2):
                    cv2.circle(vis, tuple(int(c) for c in p), 2, (0, 255, 0), -1)
        draw_hud(vis, [f"{(n + 1) / (time.perf_counter() - t0):.1f} FPS | detect every {a.detect_every} | tracks {len(tracks)}"])
        if writer is None:
            writer = cv2.VideoWriter(str(out / f"{Path(a.video).stem}_tracked.mp4"),
                                     cv2.VideoWriter_fourcc(*"mp4v"), fps_in, (w, h))
        writer.write(vis)
        n += 1
    cap.release()
    if writer:
        writer.release()
    print(f"{n} frames at {n / (time.perf_counter() - t0):.1f} FPS -> {out}")


if __name__ == "__main__":
    main()
