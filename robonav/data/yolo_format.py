"""YOLO dataset layout helpers.

Layout produced (one root shared by all sources):
    root/images/{train,val}/<source>_<name>.jpg   (symlink or copy)
    root/labels/{train,val}/<source>_<name>.txt   "cls cx cy w h" normalised
"""

from __future__ import annotations

import os
import shutil
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Tuple

import yaml

YoloBox = Tuple[int, float, float, float, float]


def xyxy_to_yolo(x1: float, y1: float, x2: float, y2: float, img_w: int, img_h: int) -> Tuple[float, float, float, float]:
    x1, x2 = max(0.0, min(x1, img_w)), max(0.0, min(x2, img_w))
    y1, y2 = max(0.0, min(y1, img_h)), max(0.0, min(y2, img_h))
    return ((x1 + x2) / 2 / img_w, (y1 + y2) / 2 / img_h, (x2 - x1) / img_w, (y2 - y1) / img_h)


def write_sample(
    root: Path,
    split: str,
    stem: str,
    image_src: Path,
    boxes: Iterable[YoloBox],
    copy: bool = False,
    min_size: float = 1e-3,
) -> int:
    """Write one image (symlink/copy) + label file. Returns number of boxes written."""
    img_dir, lbl_dir = root / "images" / split, root / "labels" / split
    img_dir.mkdir(parents=True, exist_ok=True)
    lbl_dir.mkdir(parents=True, exist_ok=True)
    dst = img_dir / f"{stem}{image_src.suffix.lower()}"
    if not dst.exists():
        if copy:
            shutil.copy2(image_src, dst)
        else:
            os.symlink(image_src.resolve(), dst)
    lines = [f"{c} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}" for c, cx, cy, w, h in boxes if w > min_size and h > min_size]
    (lbl_dir / f"{stem}.txt").write_text("\n".join(lines) + ("\n" if lines else ""))
    return len(lines)


def parse_class_map(items: Sequence[str], class_names: List[str]) -> Dict[str, int]:
    """Parse CLI pairs like ``"traffic sign=stop_sign"`` into {source_label: class_index}."""
    out = {}
    for item in items:
        src, _, dst = item.partition("=")
        if dst not in class_names:
            raise ValueError(f"unknown target class '{dst}' (expected one of {class_names})")
        out[src.strip()] = class_names.index(dst.strip())
    return out


def write_dataset_yaml(root: Path, class_names: List[str], path: Path | None = None) -> Path:
    path = path or root / "data.yaml"
    cfg = {
        "path": str(root.resolve()),
        "train": "images/train",
        "val": "images/val",
        "names": {i: n for i, n in enumerate(class_names)},
    }
    path.write_text(yaml.safe_dump(cfg, sort_keys=False))
    return path
