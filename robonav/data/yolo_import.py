"""Import an existing YOLO-format dataset (e.g. a Roboflow export, coco128) with class remapping.

Labels whose source index is not in the map are dropped, so images without mapped
classes become background negatives - useful to suppress false positives.
"""

from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import Dict

from robonav.data.yolo_format import write_sample

IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def import_yolo(images_dir: Path, labels_dir: Path, out_root: Path, split: str, index_map: Dict[int, int],
                prefix: str = "yolo", copy: bool = False) -> Counter:
    stats: Counter = Counter()
    for img in sorted(p for p in Path(images_dir).iterdir() if p.suffix.lower() in IMG_EXT):
        lbl = Path(labels_dir) / f"{img.stem}.txt"
        boxes = []
        if lbl.exists():
            for line in lbl.read_text().splitlines():
                parts = line.split()
                if len(parts) == 5 and int(parts[0]) in index_map:
                    boxes.append((index_map[int(parts[0])], *map(float, parts[1:])))
                    stats[index_map[int(parts[0])]] += 1
        write_sample(out_root, split, f"{prefix}_{img.stem}", img, boxes, copy=copy)
        stats["images" if boxes else "negatives"] += 1
    return stats
