#!/usr/bin/env python
"""Before-vs-after comparison of two models (e.g. FP32 vs INT8, dense vs pruned).

Writes side-by-side annotated images and, if --data is given, mAP for both.

    python scripts/compare.py --before yolo11n.onnx --after yolo11n_int8_static.onnx --images assets --out results/compare
"""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from robonav.annotate import draw_hud
from robonav.pipeline import NavPerception

IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def run(nav: NavPerception, frame):
    objs = nav.process(frame)
    vis = nav.annotate(frame, objs)
    return vis, objs, nav.detector.last_speed.get("inference", 0.0)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--before", required=True)
    ap.add_argument("--after", required=True)
    ap.add_argument("--images", default="assets")
    ap.add_argument("--data", help="dataset yaml for mAP comparison")
    ap.add_argument("--device", default=None)
    ap.add_argument("--all-classes", action="store_true")
    ap.add_argument("--out", default="results/compare")
    a = ap.parse_args()

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    navs = {k: NavPerception.from_config(w, keep_unknown=a.all_classes, device=a.device)
            for k, w in (("before", a.before), ("after", a.after))}
    src = Path(a.images)
    report = {"before": a.before, "after": a.after, "images": {}}
    for p in sorted(x for x in (src.iterdir() if src.is_dir() else [src]) if x.suffix.lower() in IMG_EXT):
        frame = cv2.imread(str(p))
        panels, rec = [], {}
        for k, nav in navs.items():
            run(nav, frame)  # warm-up so the timing below is representative
            vis, objs, ms = run(nav, frame)
            draw_hud(vis, [f"{k.upper()}: {Path(getattr(a, k)).name}", f"inference {ms:.1f} ms"])
            panels.append(vis)
            rec[k] = [o.as_dict() for o in objs]
        cv2.imwrite(str(out / f"{p.stem}_compare.jpg"), np.hstack(panels))
        report["images"][p.name] = rec
        print(p.name, "| before:", [o["label"] for o in rec["before"]], "| after:", [o["label"] for o in rec["after"]])

    if a.data:
        from ultralytics import YOLO

        report["map"] = {}
        for k in ("before", "after"):
            m = YOLO(getattr(a, k), task="detect").val(data=a.data, device="cpu" if getattr(a, k).endswith(".onnx") else a.device,
                                                       verbose=False, plots=False)
            report["map"][k] = {"mAP50": float(m.box.map50), "mAP50-95": float(m.box.map)}
        print(json.dumps(report["map"], indent=2))
    (out / "compare.json").write_text(json.dumps(report, indent=1))
    print("saved to", out)


if __name__ == "__main__":
    main()
