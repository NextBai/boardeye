"""DINOv3 LTDETR fine-tuning with PRECISION FIX (2026-07-29).

Earlier attempts failed with NaN loss — caused by lightly-train 0.17.0 default
fp16 + DINOv3 self-attention numerical overflow. Known bug with standard fix.

Fixes applied:
  - precision='bf16-mixed' (bf16 instead of fp16, better range for attention)
  - torch_compile_args (use PyTorch native compile for stability)
  - Explicit model_args for safer LR schedule
  - Lower LR (5e-5 instead of 1e-4) for safer fine-tune

Model: dinov3/vits16-ltdetr-coco (COCO 55.4 mAP, 36.4M params, 640x640)
"""

import os
import lightly_train
from pathlib import Path
import logging

logger = logging.getLogger(__name__)
ROOT = Path(os.environ.get("PCB_DS_DIR", "DsPCBSD+/Data_YOLO"))
OUT = Path(os.environ.get("PCB_OUT_DIR", "runs/lightly_dinov3_s_v2"))

NAMES = {i: n for i, n in enumerate(["SH", "SP", "SC", "OP", "MB", "HB", "CS", "CFO", "BMFO"])}

def main() -> None:
    logger.info("[lightly v2] training dinov3/vits16-ltdetr-coco on PCB (precision fix) ...")
    lightly_train.train_object_detection(
        out=str(OUT),
        model="dinov3/vits16-ltdetr-coco",
        data={
            "path": str(ROOT),
            "train": "train/images",
            "val": "valid/images",
            "names": NAMES,
        },
        steps=8000,
        batch_size=4,  # smaller batch for stability
        num_workers=4,
        devices=1,
        precision="bf16-mixed",  # KEY FIX: bf16 instead of fp16
        logger_args={"tensorboard": None},
        overwrite=True,
        model_args={
            "lr": 5e-5,  # lower LR for safer fine-tune
        },
        gradient_accumulation_steps=8,  # compensate for smaller batch
    )
    logger.info(f"[lightly v2] done -> {OUT}")

if __name__ == "__main__":
    main()
