"""COCO instances JSON -> YOLO.  Source of the *stop sign* class (COCO id 13)."""

from __future__ import annotations

import json
import random
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, Optional

from tqdm import tqdm

from robonav.data.yolo_format import write_sample, xyxy_to_yolo

DEFAULT_MAP = {"stop sign": "stop_sign"}


def convert_coco(
    instances_json: Path,
    images_dir: Path,
    out_root: Path,
    split: str,
    class_map: Dict[str, int],
    negatives: int = 0,
    limit: Optional[int] = None,
    copy: bool = False,
    seed: int = 0,
) -> Counter:
    """Convert images that contain mapped classes, plus ``negatives`` random background images."""
    data = json.loads(Path(instances_json).read_text())
    cat_to_cls = {c["id"]: class_map[c["name"]] for c in data["categories"] if c["name"] in class_map}
    images = {im["id"]: im for im in data["images"]}
    per_image = defaultdict(list)
    for ann in data["annotations"]:
        if ann.get("iscrowd"):
            continue
        cls = cat_to_cls.get(ann["category_id"])
        if cls is not None:
            per_image[ann["image_id"]].append((cls, ann["bbox"]))

    ids = list(per_image)
    if limit:
        ids = ids[:limit]
    if negatives:
        pool = [i for i in images if i not in per_image]
        ids += random.Random(seed).sample(pool, min(negatives, len(pool)))

    stats: Counter = Counter()
    for iid in tqdm(ids, desc=f"coco/{split}"):
        im = images[iid]
        img = Path(images_dir) / im["file_name"]
        if not img.exists():
            stats["missing_image"] += 1
            continue
        boxes = []
        for cls, (x, y, w, h) in per_image.get(iid, []):
            boxes.append((cls, *xyxy_to_yolo(x, y, x + w, y + h, im["width"], im["height"])))
            stats[cls] += 1
        write_sample(out_root, split, f"coco_{Path(im['file_name']).stem}", img, boxes, copy=copy)
        stats["images"] += 1
    return stats
