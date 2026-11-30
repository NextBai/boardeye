"""Per-class evaluation on original-only val set (read-only).

Loads a trained best.pt, runs model.val() on the original DsPCBSD+ val split
(data.yaml points val to the untouched original), prints a per-class AP table
and dumps a confusion matrix PNG. Never writes to the dataset.

Usage:
  python eval_perclass.py --weights runs/detect/yolo26x_baseline/weights/best.pt
  python eval_perclass.py --weights runs/detect/yolo26x_nwd/weights/best.pt --name nwd
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from ultralytics import YOLO

# Custom-loss checkpoints pickle their DetectionModel subclass. Register all
# variants on __main__ so torch unpickling finds them when this is the entrypoint.
ROOT = Path(__file__).resolve().parent.parent.parent
_SRC = Path(__file__).resolve().parent.parent  # src/
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from losses.nwd_loss import (
    NWDIoUDetectionModel,
    NWDDetectionModel,
    SupConDetectionModel,
    SupConMPDIoUDetectionModel,
    SupConNWDDetectionModel,
    SupConWIoUDetectionModel,
)
from losses.iou_losses import MPDIoUDetectionModel, WIoUDetectionModel
from losses.vfl_loss import VFLDetectionModel
import logging

logger = logging.getLogger(__name__)
for _cls in (
    NWDDetectionModel,
    SupConNWDDetectionModel,
    SupConDetectionModel,
    SupConWIoUDetectionModel,
    SupConMPDIoUDetectionModel,
    NWDIoUDetectionModel,
    WIoUDetectionModel,
    MPDIoUDetectionModel,
    VFLDetectionModel,
):
    setattr(sys.modules["__main__"], _cls.__name__, _cls)

DATA = str(ROOT / "DsPCBSD+_aug" / "data.yaml")

def main() -> None:
    p = argparse.ArgumentParser(description="PCB per-class evaluation (read-only val)")
    p.add_argument("--weights", required=True, help="path to best.pt")
    p.add_argument("--name", default="eval", help="run name under runs/detect/")
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--batch", type=int, default=32)
    args = p.parse_args()

    model = YOLO(args.weights)
    results = model.val(data=DATA, imgsz=args.imgsz, batch=args.batch, device=0,
                        name=args.name, exist_ok=True, verbose=False)

    box = results.box
    names = model.names
    idx = box.ap_class_index.tolist()
    maps = box.maps.tolist()  # per-class mAP50-95, ordered by ap_class_index

    per_class = {names[ci]: {"ap50_95": maps[j]} for j, ci in enumerate(idx)}
    summary = {
        "weights": str(Path(args.weights).resolve()),
        "name": args.name,
        "map50_95": float(box.map),
        "map50": float(box.map50),
        "map75": float(box.map75),
        "precision": float(box.mp),
        "recall": float(box.mr),
        "per_class": per_class,
    }
    out_dir = Path(f"runs/detect/{args.name}")
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "per_class.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))

    logger.info("\n" + "=" * 60)
    logger.info(f"  Per-class AP @ val (original-only) — {Path(args.weights).name}")
    logger.info("=" * 60)
    logger.info(f"{'class':<8}{'AP50-95':>10}{'(idx)':>7}")
    logger.info("-" * 60)
    for j, ci in enumerate(idx):
        logger.info(f"{names[ci]:<8}{maps[j]:>10.4f}{ci:>7}")
    logger.info("-" * 60)
    logger.info(f"{'mAP50-95':<8}{box.map:>10.4f}")
    logger.info(f"{'mAP50':<8}{box.map50:>10.4f}")
    logger.info(f"{'mAP75':<8}{box.map75:>10.4f}")
    logger.info(f"{'P':<8}{box.mp:>10.4f}")
    logger.info(f"{'R':<8}{box.mr:>10.4f}")
    logger.info("=" * 60)

    # confusion matrix PNG written by ultralytics into the run dir automatically.
    cm_path = Path(f"runs/detect/{args.name}/confusion_matrix.png")
    if cm_path.exists():
        logger.info(f"\nConfusion matrix: {cm_path}")
    logger.info(f"\nDone. results saved to runs/detect/{args.name}/")

if __name__ == "__main__":
    main()
