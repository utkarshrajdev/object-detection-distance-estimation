#!/usr/bin/env python
"""Produce edge-optimised variants of a detector.

    python scripts/optimize.py export   --weights best.pt                         # -> best.onnx (FP32)
    python scripts/optimize.py quantize --onnx best.onnx --mode dynamic           # -> best_int8_dynamic.onnx
    python scripts/optimize.py quantize --onnx best.onnx --mode static --calib datasets/nav/images/val
    python scripts/optimize.py prune    --weights best.pt --amount 0.3            # -> best_pruned30.pt
    python scripts/optimize.py fp16     --weights best.pt                         # -> best.onnx exported with half=True (GPU)
"""

import argparse
import json
from pathlib import Path

IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("export"); p.add_argument("--weights", required=True); p.add_argument("--imgsz", type=int, default=640)
    p = sub.add_parser("fp16"); p.add_argument("--weights", required=True); p.add_argument("--imgsz", type=int, default=640)
    p = sub.add_parser("quantize")
    p.add_argument("--onnx", required=True)
    p.add_argument("--mode", choices=["dynamic", "static"], default="static")
    p.add_argument("--calib", type=Path, help="folder of calibration images (static mode)")
    p.add_argument("--n-calib", type=int, default=100)
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--out")
    p = sub.add_parser("prune")
    p.add_argument("--weights", required=True)
    p.add_argument("--amount", type=float, default=0.3, help="fraction of conv weights to zero")
    p.add_argument("--out")
    a = ap.parse_args()

    if a.cmd == "export":
        from robonav.optimize.quantize import export_onnx

        print("exported", export_onnx(a.weights, a.imgsz))

    elif a.cmd == "fp16":
        from ultralytics import YOLO

        from robonav.detector import select_device

        dev = select_device()
        if dev == "cpu":
            raise SystemExit("FP16 export needs a CUDA GPU")
        print("exported", YOLO(a.weights).export(format="onnx", imgsz=a.imgsz, half=True, device=dev))

    elif a.cmd == "quantize":
        from robonav.optimize.quantize import quantize_dynamic_int8, quantize_static_int8

        src = Path(a.onnx)
        out = Path(a.out) if a.out else src.with_name(f"{src.stem}_int8_{a.mode}.onnx")
        if a.mode == "dynamic":
            quantize_dynamic_int8(src, out)
        else:
            if not a.calib:
                raise SystemExit("--calib <image folder> is required for static quantisation")
            imgs = [p for p in Path(a.calib).rglob("*") if p.suffix.lower() in IMG_EXT]
            quantize_static_int8(src, out, imgs, a.imgsz, a.n_calib)
        print(f"{src.name}: {src.stat().st_size / 1e6:.1f} MB -> {out.name}: {out.stat().st_size / 1e6:.1f} MB")

    elif a.cmd == "prune":
        from ultralytics import YOLO

        from robonav.optimize.prune import global_l1_prune, sparsity

        model = YOLO(a.weights)
        before = sparsity(model.model)
        after = global_l1_prune(model.model, a.amount)
        out = a.out or str(Path(a.weights).with_name(f"{Path(a.weights).stem}_pruned{int(a.amount * 100)}.pt"))
        model.save(out)
        print(json.dumps({"before": before, "after": after, "saved": out}, indent=2))
        print("Tip: fine-tune the pruned model for a few epochs (scripts/train.py --weights", out, "--freeze 0) "
              "to recover accuracy; note masks are not kept during re-training.")


if __name__ == "__main__":
    main()
