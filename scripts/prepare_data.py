#!/usr/bin/env python
"""Build YOLO-format datasets.

Navigation dataset (cone / barrier / stop_sign), mixing sources into one root:
    python scripts/prepare_data.py nuimages --meta datasets/raw/nuimages/v1.0-train \
        --dataroot datasets/raw/nuimages --split train --out datasets/nav
    python scripts/prepare_data.py nuimages --meta datasets/raw/nuimages/v1.0-val \
        --dataroot datasets/raw/nuimages --split val --out datasets/nav
    python scripts/prepare_data.py coco --json datasets/raw/coco/annotations/instances_train2017.json \
        --images datasets/raw/coco/train2017 --split train --out datasets/nav --negatives 2000
    python scripts/prepare_data.py coco --json datasets/raw/coco/annotations/instances_val2017.json \
        --images datasets/raw/coco/val2017 --split val --out datasets/nav
    python scripts/prepare_data.py yaml --out datasets/nav

Any Pascal-VOC XML dataset (auto train/val split), e.g. a small cone set:
    python scripts/prepare_data.py voc --annotations datasets/raw/hf_cones/cone_dataset/annotations \
        --images datasets/raw/hf_cones/cone_dataset --out datasets/nav --prefix hfcone

Existing YOLO-format data with index remapping; unmapped images become negatives:
    python scripts/prepare_data.py yolo --images datasets/raw/coco128/images/train2017 \
        --labels datasets/raw/coco128/labels/train2017 --out datasets/nav --map 11=stop_sign --prefix coco128

BDD100K driving-domain dataset (its own 10 classes, optional pre-training stage):
    python scripts/prepare_data.py bdd100k --labels datasets/raw/bdd100k/labels/det_20/det_train.json \
        --images datasets/raw/bdd100k/images/100k/train --split train --out datasets/bdd100k
    (same for val) then: python scripts/prepare_data.py yaml --out datasets/bdd100k --bdd
"""

import argparse
from pathlib import Path

from robonav.classes import ClassRegistry
from robonav.data import bdd100k, coco, nuimages, voc
from robonav.data.yolo_import import import_yolo
from robonav.data.yolo_format import parse_class_map, write_dataset_yaml


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--objects", default="configs/objects.yaml")
    sub = ap.add_subparsers(dest="cmd", required=True)

    def common(p):
        p.add_argument("--out", type=Path, required=True)
        p.add_argument("--split", choices=["train", "val"], default="train")
        p.add_argument("--limit", type=int)
        p.add_argument("--copy", action="store_true", help="copy images instead of symlinking")
        p.add_argument("--map", nargs="*", default=None, help='source=target pairs, e.g. "stop sign=stop_sign"')

    p = sub.add_parser("bdd100k"); common(p)
    p.add_argument("--labels", type=Path, required=True)
    p.add_argument("--images", type=Path, required=True)
    p.add_argument("--keep-empty", action="store_true")

    p = sub.add_parser("nuimages"); common(p)
    p.add_argument("--meta", type=Path, required=True)
    p.add_argument("--dataroot", type=Path, required=True)

    p = sub.add_parser("coco"); common(p)
    p.add_argument("--json", type=Path, required=True)
    p.add_argument("--images", type=Path, required=True)
    p.add_argument("--negatives", type=int, default=0, help="background images without targets")

    p = sub.add_parser("voc"); common(p)
    p.add_argument("--annotations", type=Path, required=True)
    p.add_argument("--images", type=Path, required=True)
    p.add_argument("--val-fraction", type=float, default=0.2)
    p.add_argument("--prefix", default="voc")

    p = sub.add_parser("yolo"); common(p)
    p.add_argument("--images", type=Path, required=True)
    p.add_argument("--labels", type=Path, required=True)
    p.add_argument("--prefix", default="yolo")

    p = sub.add_parser("yaml")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--bdd", action="store_true", help="use the 10 BDD100K classes")

    a = ap.parse_args()
    names = ClassRegistry.from_yaml(a.objects).keys

    if a.cmd == "yaml":
        print("wrote", write_dataset_yaml(a.out, bdd100k.BDD100K_CLASSES if a.bdd else names))
        return

    if a.cmd == "bdd100k":
        cmap = parse_class_map(a.map, names) if a.map else None  # default: all 10 BDD classes
        stats = bdd100k.convert_bdd100k(a.labels, a.images, a.out, a.split, cmap, a.keep_empty, a.limit, a.copy)
    elif a.cmd == "nuimages":
        cmap = parse_class_map(a.map or [f"{k}={v}" for k, v in nuimages.DEFAULT_MAP.items()], names)
        stats = nuimages.convert_nuimages(a.meta, a.dataroot, a.out, a.split, cmap, limit=a.limit, copy=a.copy)
    elif a.cmd == "yolo":
        # --map takes source_index=target_class, e.g. "11=stop_sign" for COCO-80 indexing
        imap = {int(k): names.index(v) for k, _, v in (m.partition("=") for m in (a.map or []))}
        stats = import_yolo(a.images, a.labels, a.out, a.split, imap, a.prefix, a.copy)
    elif a.cmd == "voc":
        cmap = parse_class_map(a.map or [f"{k}={v}" for k, v in voc.DEFAULT_MAP.items()], names)
        stats = voc.convert_voc(a.annotations, a.images, a.out, cmap, a.val_fraction, a.prefix, copy=a.copy)
    else:
        cmap = parse_class_map(a.map or [f"{k}={v}" for k, v in coco.DEFAULT_MAP.items()], names)
        stats = coco.convert_coco(a.json, a.images, a.out, a.split, cmap, a.negatives, a.limit, a.copy)
    print(dict(stats))


if __name__ == "__main__":
    main()
