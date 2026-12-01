"""BDD100K detection labels -> YOLO.

Supports the ``det_20`` JSON format (a list of frames):
    [{"name": "b1c66a42-6f7d68ca.jpg",
      "labels": [{"category": "traffic sign", "box2d": {"x1":..,"y1":..,"x2":..,"y2":..}}, ...]}]

BDD100K's 10 detection classes are: pedestrian, rider, car, truck, bus, train,
motorcycle, bicycle, traffic light, traffic sign. It has NO cone / barrier /
stop-sign class, so it is used here as a *driving-domain* pre-training stage
(all 10 classes), after which the model is fine-tuned on the navigation classes.
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Dict, Optional

from tqdm import tqdm

from robonav.data.yolo_format import write_sample, xyxy_to_yolo

BDD100K_CLASSES = [
    "pedestrian", "rider", "car", "truck", "bus",
    "train", "motorcycle", "bicycle", "traffic light", "traffic sign",
]
BDD_W, BDD_H = 1280, 720


def convert_bdd100k(
    labels_json: Path,
    images_dir: Path,
    out_root: Path,
    split: str,
    class_map: Optional[Dict[str, int]] = None,
    keep_empty: bool = False,
    limit: Optional[int] = None,
    copy: bool = False,
) -> Counter:
    class_map = class_map if class_map is not None else {c: i for i, c in enumerate(BDD100K_CLASSES)}
    frames = json.loads(Path(labels_json).read_text())
    stats: Counter = Counter()
    for frame in tqdm(frames[:limit] if limit else frames, desc=f"bdd100k/{split}"):
        img = Path(images_dir) / frame["name"]
        if not img.exists():
            stats["missing_image"] += 1
            continue
        boxes = []
        for lab in frame.get("labels") or []:
            cls = class_map.get(lab.get("category"))
            b = lab.get("box2d")
            if cls is None or b is None:
                continue
            boxes.append((cls, *xyxy_to_yolo(b["x1"], b["y1"], b["x2"], b["y2"], BDD_W, BDD_H)))
            stats[lab["category"]] += 1
        if boxes or keep_empty:
            write_sample(out_root, split, f"bdd_{Path(frame['name']).stem}", img, boxes, copy=copy)
            stats["images"] += 1
    return stats
