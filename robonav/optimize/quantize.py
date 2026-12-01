"""ONNX export and INT8 post-training quantisation with ONNX Runtime.

* dynamic : weights INT8 offline, activations quantised on the fly. No data needed.
* static  : weights + activations INT8 (QDQ format) using calibration images.
            Detection-head post-processing (DFL decode, concat, sigmoid) is kept in
            FP32 because quantising box decoding badly hurts localisation.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Iterable, List, Optional

import cv2
import numpy as np


def letterbox(img: np.ndarray, size: int = 640, color=(114, 114, 114)) -> np.ndarray:
    h, w = img.shape[:2]
    r = min(size / h, size / w)
    nh, nw = int(round(h * r)), int(round(w * r))
    resized = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
    top, left = (size - nh) // 2, (size - nw) // 2
    out = np.full((size, size, 3), color, dtype=np.uint8)
    out[top:top + nh, left:left + nw] = resized
    return out


def preprocess(img_bgr: np.ndarray, size: int = 640) -> np.ndarray:
    """BGR uint8 -> 1x3xSxS float32 RGB in [0, 1], matching Ultralytics."""
    x = letterbox(img_bgr, size)[:, :, ::-1].transpose(2, 0, 1)
    return np.ascontiguousarray(x, dtype=np.float32)[None] / 255.0


def export_onnx(weights: str, imgsz: int = 640, opset: Optional[int] = None) -> Path:
    from ultralytics import YOLO

    kwargs = dict(format="onnx", imgsz=imgsz, simplify=True, dynamic=False)
    if opset:
        kwargs["opset"] = opset
    return Path(YOLO(weights).export(**kwargs))


def _copy_metadata(src: Path, dst: Path) -> None:
    """Ultralytics reads class names/stride/imgsz from ONNX metadata; quantisation drops it."""
    import onnx

    s, d = onnx.load(str(src)), onnx.load(str(dst))
    del d.metadata_props[:]
    for p in s.metadata_props:
        d.metadata_props.add(key=p.key, value=p.value)
    onnx.save(d, str(dst))


def _head_nodes(onnx_path: Path) -> List[str]:
    """Names of non-Conv nodes in the final (Detect) module plus anything after it."""
    import onnx

    model = onnx.load(str(onnx_path))
    idx = [int(m.group(1)) for n in model.graph.node if (m := re.match(r"/model\.(\d+)/", n.name))]
    if not idx:
        return []
    head = max(idx)
    out = []
    for n in model.graph.node:
        m = re.match(r"/model\.(\d+)/", n.name)
        in_head = m is not None and int(m.group(1)) == head
        after = m is None  # un-prefixed tail ops
        if (in_head and (n.op_type != "Conv" or "/dfl/" in n.name)) or after:
            out.append(n.name)
    return out


class _ImageCalibrationReader:
    def __init__(self, input_name: str, images: List[Path], imgsz: int):
        self.input_name, self.images, self.imgsz = input_name, images, imgsz
        self._it = iter(images)

    def get_next(self):
        for p in self._it:
            img = cv2.imread(str(p))
            if img is not None:
                return {self.input_name: preprocess(img, self.imgsz)}
        return None

    def rewind(self):
        self._it = iter(self.images)


def quantize_dynamic_int8(onnx_in: Path, onnx_out: Path) -> Path:
    from onnxruntime.quantization import QuantType, quantize_dynamic

    quantize_dynamic(str(onnx_in), str(onnx_out), weight_type=QuantType.QUInt8)
    _copy_metadata(Path(onnx_in), Path(onnx_out))
    return Path(onnx_out)


def quantize_static_int8(
    onnx_in: Path,
    onnx_out: Path,
    calib_images: Iterable[Path],
    imgsz: int = 640,
    max_images: int = 100,
    per_channel: bool = True,
) -> Path:
    import onnxruntime as ort
    from onnxruntime.quantization import CalibrationMethod, QuantFormat, QuantType, quantize_static
    from onnxruntime.quantization.shape_inference import quant_pre_process

    onnx_in, onnx_out = Path(onnx_in), Path(onnx_out)
    pre = onnx_out.with_name(onnx_out.stem + "_pre.onnx")
    quant_pre_process(str(onnx_in), str(pre), skip_symbolic_shape=True)
    input_name = ort.InferenceSession(str(pre), providers=["CPUExecutionProvider"]).get_inputs()[0].name
    images = sorted(calib_images)[:max_images]
    if not images:
        raise ValueError("static quantisation needs calibration images")
    quantize_static(
        str(pre),
        str(onnx_out),
        _ImageCalibrationReader(input_name, images, imgsz),
        quant_format=QuantFormat.QDQ,
        activation_type=QuantType.QUInt8,
        weight_type=QuantType.QInt8,
        per_channel=per_channel,
        calibrate_method=CalibrationMethod.MinMax,
        nodes_to_exclude=_head_nodes(pre),
    )
    pre.unlink(missing_ok=True)
    _copy_metadata(onnx_in, onnx_out)
    return onnx_out
