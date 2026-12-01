"""FPS benchmarking of detection models on CPU / GPU (CUDA or Apple MPS)."""

from __future__ import annotations

import gzip
import io
import platform
import statistics
import time
from pathlib import Path
from typing import Dict, List

import numpy as np


def available_devices() -> List[str]:
    devs = ["cpu"]
    try:
        import torch

        if torch.cuda.is_available():
            devs.append("cuda:0")
        elif torch.backends.mps.is_available():
            devs.append("mps")
    except ImportError:
        pass
    return devs


def device_name(device: str) -> str:
    if device.startswith("cuda"):
        import torch

        return torch.cuda.get_device_name(0)
    if device == "mps":
        return f"Apple GPU (MPS, {platform.machine()})"
    return platform.processor() or platform.machine()


def model_size_mb(path: str) -> Dict[str, float]:
    raw = Path(path).read_bytes()
    buf = io.BytesIO()
    with gzip.GzipFile(fileobj=buf, mode="wb", compresslevel=6) as f:
        f.write(raw)
    return {"size_mb": len(raw) / 1e6, "gzip_mb": buf.tell() / 1e6}


def benchmark_model(
    weights: str,
    frames: List[np.ndarray],
    device: str = "cpu",
    imgsz: int = 640,
    warmup: int = 10,
    iters: int = 100,
    half: bool = False,
) -> Dict[str, float]:
    """Time the full predict() call (preprocess + inference + NMS) over ``iters`` frames."""
    from ultralytics import YOLO

    model = YOLO(weights, task="detect")
    kw = dict(imgsz=imgsz, device=device, verbose=False, conf=0.25, **({"half": True} if half else {}))
    for i in range(warmup):
        model.predict(frames[i % len(frames)], **kw)

    wall, infer = [], []
    for i in range(iters):
        t0 = time.perf_counter()
        r = model.predict(frames[i % len(frames)], **kw)[0]
        wall.append((time.perf_counter() - t0) * 1000.0)
        infer.append(r.speed["inference"])
    mean_wall = statistics.mean(wall)
    return {
        "model": Path(weights).name,
        "device": device,
        "imgsz": imgsz,
        "latency_ms": mean_wall,
        "latency_p90_ms": float(np.percentile(wall, 90)),
        "inference_ms": statistics.mean(infer),
        "fps": 1000.0 / mean_wall,
        "inference_fps": 1000.0 / statistics.mean(infer),
        **model_size_mb(weights),
    }


def to_markdown(rows: List[Dict]) -> str:
    head = "| Model | Device | Size (MB) | gzip (MB) | Inference (ms) | End-to-end (ms) | FPS (e2e) |\n"
    head += "|---|---|---:|---:|---:|---:|---:|\n"
    for r in rows:
        head += (
            f"| {r['model']} | {r['device']} | {r['size_mb']:.1f} | {r['gzip_mb']:.1f} | "
            f"{r['inference_ms']:.1f} | {r['latency_ms']:.1f} | {r['fps']:.1f} |\n"
        )
    return head
