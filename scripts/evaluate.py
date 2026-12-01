#!/usr/bin/env python
"""mAP of several model variants on the same validation set (accuracy side of before-vs-after).

    python scripts/evaluate.py --data datasets/nav/data.yaml --models best.pt best.onnx best_int8_static.onnx
"""

import argparse
import json
from pathlib import Path

from robonav.detector import select_device


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True)
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--out", default="results/accuracy")
    a = ap.parse_args()

    from ultralytics import YOLO

    rows = []
    for m in a.models:
        dev = "cpu" if m.endswith(".onnx") else select_device()
        r = YOLO(m, task="detect").val(data=a.data, imgsz=a.imgsz, device=dev, batch=1, plots=False, verbose=False)
        rows.append({"model": Path(m).name, "mAP50": float(r.box.map50), "mAP50-95": float(r.box.map),
                     "precision": float(r.box.mp), "recall": float(r.box.mr)})
        print(rows[-1])
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    md = "| Model | mAP50 | mAP50-95 | Precision | Recall |\n|---|---:|---:|---:|---:|\n"
    md += "".join(f"| {r['model']} | {r['mAP50']:.3f} | {r['mAP50-95']:.3f} | {r['precision']:.3f} | {r['recall']:.3f} |\n" for r in rows)
    (out / "accuracy.md").write_text(md)
    (out / "accuracy.json").write_text(json.dumps(rows, indent=2))
    print("\n" + md)


if __name__ == "__main__":
    main()
