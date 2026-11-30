"""LightlyTrain DINOv3 LTDETR fine-tuning for PCB Detect (2026-07-29).

LightlyTrain v0.17.0 supports DINOv3-based LTDETR models pretrained on COCO.
Direct fine-tuning from COCO weights should converge much faster than training
from scratch, since DINOv3 features are already strong for general object
detection.

The strongest COCO-pretrained models:
  - dinov3/vits16-ltdetr-coco       55.4 mAP  36.4M params  640x640
  - dinov3/convnext-small-ltdetr-coco 56.9 mAP  82.7M params  640x640
  - dinov3/convnext-base-ltdetr-coco   58.6 mAP 121.0M params  640x640
  - dinov3/convnext-large-ltdetr-coco  60.0 mAP 230.0M params  640x640

YOLO26x baseline = 56.9 mAP COCO (smaller model).
PCB 0.4896 mAP = lower because it's a domain-specific dataset (sub-30px defects).

Strategy:
  - Use dinov3/vits16-ltdetr-coco (36.4M params, 55.4 mAP COCO)
  - COCO-pretrained weights → only need to fine-tune the detection head
  - 8000 steps (~10 epochs) should match or exceed baseline 0.4896
  - YOLO format (images/ + labels/ tree, pointed to by PCB_DS_DIR)

Fixes from initial attempt:
  - reuse_class_head=False (was causing NaN loss / lr=0)
  - Explicit model_args with lr=1e-4
  - More num_workers (8) for faster data loading
  - batch_size=8 to fit DINOv3 ViT-S in 32GB
"""

import os
import sys
from pathlib import Path

import lightly_train
import logging

logger = logging.getLogger(__name__)
ROOT = Path(os.environ.get("PCB_DS_DIR", "DsPCBSD+/Data_YOLO"))
OUT = Path(os.environ.get("PCB_OUT_DIR", "runs/lightly_dinov3_s"))

# Class names in PCB order
NAMES = {i: n for i, n in enumerate(["SH", "SP", "SC", "OP", "MB", "HB", "CS", "CFO", "BMFO"])}

def main() -> None:
    logger.info("[lightly] training dinov3/vits16-ltdetr-coco on PCB ...")
    logger.info(f"[lightly] data root: {ROOT}")
    logger.info(f"[lightly] out: {OUT}")
    lightly_train.train_object_detection(
        out=str(OUT),
        model="dinov3/vits16-ltdetr-coco",
        data={
            "path": str(ROOT),
            "train": "train/images",
            "val": "valid/images",
            "names": NAMES,
        },
        steps=8000,  # ~10 epochs at 11972 imgs / batch 8 effective 16 = 1500 steps/ep
        batch_size=8,
        num_workers=8,
        devices=1,
        logger_args={"tensorboard": None},  # avoid tensorboard "log -1" bug on Windows
        overwrite=True,
        # Explicit model_args: explicit lr
        model_args={"lr": 1e-4},
    )
    logger.info(f"[lightly] done -> {OUT}")

if __name__ == "__main__":
    main()
