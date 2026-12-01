"""nuImages (nuScenes 2D) -> YOLO.  Source of the *cone* and *barrier* classes.

Expects the standard nuImages metadata folder (e.g. ``v1.0-train``) containing
``category.json``, ``object_ann.json`` and ``sample_data.json``; ``dataroot`` is the
folder holding ``samples/``.
"""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, Optional

from tqdm import tqdm

from robonav.data.yolo_format import write_sample, xyxy_to_yolo

DEFAULT_MAP = {"movable_object.trafficcone": "cone", "movable_object.barrier": "barrier"}


def convert_nuimages(
    meta_dir: Path,
    dataroot: Path,
    out_root: Path,
    split: str,
    class_map: Dict[str, int],
    keep_empty: bool = False,
    limit: Optional[int] = None,
    copy: bool = False,
) -> Counter:
    meta_dir = Path(meta_dir)
    cats = {c["token"]: c["name"] for c in json.loads((meta_dir / "category.json").read_text())}
    sdata = {s["token"]: s for s in json.loads((meta_dir / "sample_data.json").read_text()) if s.get("is_key_frame", True)}
    per_image = defaultdict(list)
    for ann in json.loads((meta_dir / "object_ann.json").read_text()):
        cls = class_map.get(cats.get(ann["category_token"], ""))
        if cls is not None and ann["sample_data_token"] in sdata:
            per_image[ann["sample_data_token"]].append((cls, ann["bbox"]))

    tokens = list(sdata) if keep_empty else list(per_image)
    stats: Counter = Counter()
    for tok in tqdm(tokens[:limit] if limit else tokens, desc=f"nuimages/{split}"):
        sd = sdata[tok]
        img = Path(dataroot) / sd["filename"]
        if not img.exists():
            stats["missing_image"] += 1
            continue
        W, H = sd["width"], sd["height"]
        boxes = [(c, *xyxy_to_yolo(*bb, W, H)) for c, bb in per_image.get(tok, [])]
        for c, _ in per_image.get(tok, []):
            stats[c] += 1
        write_sample(out_root, split, f"nuim_{Path(sd['filename']).stem}", img, boxes, copy=copy)
        stats["images"] += 1
    return stats
