#!/usr/bin/env python
"""Fine-tune a COCO-pretrained YOLO detector (transfer learning).

Recommended two-phase schedule:
  1) head-only warm-up, backbone frozen   : --freeze 10 --epochs 10
  2) full fine-tune at a lower LR         : --weights runs/nav/phase1/weights/best.pt --freeze 0 --lr0 0.002

Example:
    python scripts/train.py --data datasets/nav/data.yaml --weights yolo11n.pt --epochs 50 --name nav_yolo11n
"""

import argparse
from pathlib import Path

from robonav.detector import select_device


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True, help="dataset yaml")
    ap.add_argument("--weights", default="yolo11n.pt", help="pretrained checkpoint (yolo11n/yolov8n/... or your own)")
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--freeze", type=int, default=10, help="freeze first N modules (10 = whole backbone)")
    ap.add_argument("--lr0", type=float, default=0.01)
    ap.add_argument("--patience", type=int, default=15)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--device", default=None)
    ap.add_argument("--project", default="runs/nav")
    ap.add_argument("--name", default="train")
    ap.add_argument("--fraction", type=float, default=1.0, help="use a fraction of the train set (quick runs)")
    a = ap.parse_args()

    from ultralytics import YOLO

    model = YOLO(a.weights)
    model.train(
        data=a.data,
        epochs=a.epochs,
        imgsz=a.imgsz,
        batch=a.batch,
        freeze=a.freeze or None,
        lr0=a.lr0,
        patience=a.patience,
        workers=a.workers,
        device=select_device(a.device),
        project=str(Path(a.project).resolve()),  # ultralytics>=8.4 nests relative paths under runs/detect
        name=a.name,
        fraction=a.fraction,
        cos_lr=True,
        close_mosaic=5,
        # small, thin objects (cones, distant signs) -> keep scale aug moderate, no vertical flips
        scale=0.5,
        flipud=0.0,
        fliplr=0.5,
    )
    metrics = model.val(data=a.data, imgsz=a.imgsz, device=select_device(a.device))
    print(f"mAP50={metrics.box.map50:.4f}  mAP50-95={metrics.box.map:.4f}")


if __name__ == "__main__":
    main()
