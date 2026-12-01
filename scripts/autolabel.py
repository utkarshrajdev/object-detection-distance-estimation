#!/usr/bin/env python
"""Pseudo-label images for the navigation classes with an open-vocabulary teacher (YOLO-World).

BDD100K has no cone / barrier / stop-sign class, but its 100k driving frames *contain*
plenty of them. A large zero-shot teacher labels those frames once (offline), and the
small edge student (yolo11n) is then fine-tuned on the result - knowledge distillation
that turns BDD100K into a usable training set for this task.

    python scripts/autolabel.py --images datasets/raw/bdd100k/images/100k/train \
        --out datasets/nav_bdd_pseudo --split train --teacher yolov8x-worldv2.pt --conf 0.3 --limit 20000
"""

import argparse
from collections import Counter
from pathlib import Path

from tqdm import tqdm

from robonav.classes import ClassRegistry
from robonav.data.yolo_format import write_dataset_yaml, write_sample, xyxy_to_yolo
from robonav.detector import DEFAULT_PROMPTS, YoloDetector

IMG_EXT = {".jpg", ".jpeg", ".png"}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--images", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--split", choices=["train", "val"], default="train")
    ap.add_argument("--teacher", default="yolov8x-worldv2.pt")
    ap.add_argument("--prompts", nargs="*", default=DEFAULT_PROMPTS)
    ap.add_argument("--conf", type=float, default=0.3, help="higher = cleaner but fewer pseudo-labels")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--keep-empty", type=float, default=0.1, help="fraction of empty frames kept as negatives")
    ap.add_argument("--objects", default="configs/objects.yaml")
    a = ap.parse_args()

    reg = ClassRegistry.from_yaml(a.objects)
    teacher = YoloDetector(a.teacher, conf=a.conf, prompts=a.prompts)
    paths = sorted(p for p in a.images.rglob("*") if p.suffix.lower() in IMG_EXT)[: a.limit]
    stats, empty_kept = Counter(), 0
    import cv2

    for i, p in enumerate(tqdm(paths, desc="autolabel")):
        img = cv2.imread(str(p))
        if img is None:
            continue
        H, W = img.shape[:2]
        boxes = []
        for d in teacher(img):
            prior = reg.resolve(d.label)
            if prior:
                boxes.append((reg.index(prior.key), *xyxy_to_yolo(*d.xyxy, W, H)))
                stats[prior.key] += 1
        if not boxes:
            if empty_kept >= a.keep_empty * (i + 1):
                continue
            empty_kept += 1
        write_sample(a.out, a.split, f"pl_{p.stem}", p, boxes)
        stats["images"] += 1
    write_dataset_yaml(a.out, reg.keys)
    print(dict(stats))


if __name__ == "__main__":
    main()
