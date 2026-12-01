#!/usr/bin/env python
"""Record FPS of several models on CPU and GPU, write a markdown table + JSON.

    python scripts/benchmark.py --models yolo11n.pt yolo11n.onnx yolo11n_int8_static.onnx yolov8n.pt yolo11s.pt \
        --images assets --iters 100 --out results/benchmark
ONNX models run with ONNX Runtime on CPU only (CUDA needs onnxruntime-gpu).
"""

import argparse
import json
import platform
from pathlib import Path

import cv2

from robonav.optimize.benchmark import available_devices, benchmark_model, device_name, to_markdown

IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--images", default="assets")
    ap.add_argument("--devices", nargs="*", default=None, help="default: cpu + cuda/mps if available")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--iters", type=int, default=100)
    ap.add_argument("--warmup", type=int, default=10)
    ap.add_argument("--out", default="results/benchmark")
    a = ap.parse_args()

    src = Path(a.images)
    paths = sorted(p for p in (src.iterdir() if src.is_dir() else [src]) if p.suffix.lower() in IMG_EXT)
    frames = [cv2.imread(str(p)) for p in paths]
    frames = [f for f in frames if f is not None]
    if not frames:
        raise SystemExit(f"no images found in {src}")
    devices = a.devices or available_devices()

    rows = []
    for m in a.models:
        for d in devices:
            if m.endswith(".onnx") and d != "cpu":
                continue
            r = benchmark_model(m, frames, d, a.imgsz, a.warmup, a.iters)
            r["device_name"] = device_name(d)
            print(f"{r['model']:<32} {d:<6} inference {r['inference_ms']:6.1f} ms   e2e {r['latency_ms']:6.1f} ms   {r['fps']:6.1f} FPS")
            rows.append(r)

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    md = f"Host: {platform.platform()} | CPU: {device_name('cpu')} | imgsz {a.imgsz} | {a.iters} iters\n\n" + to_markdown(rows)
    (out / "benchmark.md").write_text(md)
    (out / "benchmark.json").write_text(json.dumps(rows, indent=2))
    print("\n" + md)


if __name__ == "__main__":
    main()
