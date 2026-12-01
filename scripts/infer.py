#!/usr/bin/env python
"""Detect navigation objects and annotate them with geometric distance ("Cone, 1.5m").

    python scripts/infer.py --weights runs/nav/train/weights/best.pt --source assets/ --out results/infer
    python scripts/infer.py --weights yolo11n.pt --source video.mp4 --out results/video
    python scripts/infer.py --weights yolo11n.pt --source 0 --show        # webcam
"""

import argparse
import json
import time
from pathlib import Path

import cv2
from dataclasses import replace

from robonav.annotate import draw_hud
from robonav.camera import pitch_from_horizon
from robonav.pipeline import NavPerception

IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def iter_images(src: Path):
    if src.is_dir():
        yield from sorted(p for p in src.iterdir() if p.suffix.lower() in IMG_EXT)
    else:
        yield src


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--weights", default="yolo11n.pt")
    ap.add_argument("--source", required=True, help="image, folder, video or webcam index")
    ap.add_argument("--horizon", type=float, default=None,
                    help="image row of the horizon (pixels in the input frame); overrides the config pitch")
    ap.add_argument("--out", default="results/infer")
    ap.add_argument("--camera", default="configs/camera.yaml")
    ap.add_argument("--objects", default="configs/objects.yaml")
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--device", default=None)
    ap.add_argument("--all-classes", action="store_true", help="also draw non-navigation classes")
    ap.add_argument("--show", action="store_true")
    a = ap.parse_args()

    nav = NavPerception.from_config(a.weights, a.camera, a.objects, keep_unknown=a.all_classes,
                                    conf=a.conf, imgsz=a.imgsz, device=a.device)
    if a.horizon is not None:  # horizon row is given for the reference camera resolution
        K = nav.estimator.intrinsics
        nav.estimator.mount = replace(nav.estimator.mount, pitch_deg=pitch_from_horizon(a.horizon, K))
        print(f"pitch from horizon: {nav.estimator.mount.pitch_deg:+.2f} deg")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    src = Path(a.source)

    if a.source.isdigit() or src.suffix.lower() not in IMG_EXT and not src.is_dir():
        cap = cv2.VideoCapture(int(a.source) if a.source.isdigit() else str(src))
        fps_in = cap.get(cv2.CAP_PROP_FPS) or 30
        writer, records, n, t0 = None, [], 0, time.perf_counter()
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            objs = nav.process(frame)
            vis = nav.annotate(frame, objs)
            fps = (n + 1) / (time.perf_counter() - t0)
            draw_hud(vis, [f"{fps:.1f} FPS  ({nav.detector.device})"])
            if writer is None:
                name = "webcam.mp4" if a.source.isdigit() else f"{src.stem}_annotated.mp4"
                writer = cv2.VideoWriter(str(out / name), cv2.VideoWriter_fourcc(*"mp4v"), fps_in, vis.shape[1::-1])
            writer.write(vis)
            records.append({"frame": n, "objects": [o.as_dict() for o in objs]})
            n += 1
            if a.show:
                cv2.imshow("robonav", vis)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
        cap.release()
        if writer:
            writer.release()
        (out / "detections.json").write_text(json.dumps(records, indent=1))
        print(f"{n} frames, {n / (time.perf_counter() - t0):.1f} FPS -> {out}")
        return

    all_records = {}
    for p in iter_images(src):
        frame = cv2.imread(str(p))
        if frame is None:
            continue
        objs = nav.process(frame)
        cv2.imwrite(str(out / f"{p.stem}_annotated.jpg"), nav.annotate(frame, objs))
        all_records[p.name] = [o.as_dict() for o in objs]
        print(f"{p.name}: " + (", ".join(o.label for o in objs) or "no navigation objects"))
        if a.show:
            cv2.imshow("robonav", nav.annotate(frame, objs))
            cv2.waitKey(0)
    (out / "detections.json").write_text(json.dumps(all_records, indent=1))
    print("saved to", out)


if __name__ == "__main__":
    main()
