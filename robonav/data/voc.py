"""Pascal VOC XML -> YOLO (many small public cone / sign datasets ship in this format)."""

from __future__ import annotations

import random
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path
from typing import Dict, Optional

from robonav.data.yolo_format import write_sample, xyxy_to_yolo

DEFAULT_MAP = {"trafficcone": "cone", "traffic_cone": "cone", "cone": "cone", "barrier": "barrier", "stop sign": "stop_sign",
               "stop": "stop_sign"}
IMG_EXT = (".jpg", ".jpeg", ".png")


def _find_image(images_dir: Path, filename: str) -> Optional[Path]:
    stem = Path(filename).stem if Path(filename).suffix.lower() in IMG_EXT else filename
    for ext in IMG_EXT:
        p = images_dir / f"{stem}{ext}"
        if p.exists():
            return p
    return None


def convert_voc(
    annotations_dir: Path,
    images_dir: Path,
    out_root: Path,
    class_map: Dict[str, int],
    val_fraction: float = 0.2,
    prefix: str = "voc",
    seed: int = 0,
    copy: bool = False,
) -> Counter:
    """Convert every XML in ``annotations_dir``; randomly split into train / val."""
    xmls = sorted(Path(annotations_dir).glob("*.xml"))
    random.Random(seed).shuffle(xmls)
    n_val = int(round(len(xmls) * val_fraction))
    stats: Counter = Counter()
    for i, x in enumerate(xmls):
        root = ET.parse(x).getroot()
        img = _find_image(Path(images_dir), root.findtext("filename") or x.stem)
        if img is None:
            stats["missing_image"] += 1
            continue
        W, H = int(root.findtext("size/width")), int(root.findtext("size/height"))
        boxes = []
        for obj in root.iter("object"):
            cls = class_map.get((obj.findtext("name") or "").strip().lower())
            if cls is None:
                continue
            bb = obj.find("bndbox")
            x1, y1, x2, y2 = (float(bb.findtext(k)) for k in ("xmin", "ymin", "xmax", "ymax"))
            boxes.append((cls, *xyxy_to_yolo(x1, y1, x2, y2, W, H)))
            stats[cls] += 1
        split = "val" if i < n_val else "train"
        write_sample(out_root, split, f"{prefix}_{x.stem}", img, boxes, copy=copy)
        stats[f"images_{split}"] += 1
    return stats
