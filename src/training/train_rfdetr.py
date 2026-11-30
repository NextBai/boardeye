"""RF-DETR transfer learning for PCB Detect (2026-07-29).

RF-DETR (Roboflow, 2025-07) is the latest SOTA DETR variant. After D-FINE-S
failed (mAP=0.0009 at ep2), try RF-DETR-Small which uses a different pretraining
(DINOv2 + custom encoder) and may be more robust on small defect transfer.

RF-DETR expects COCO format (not YOLO). Layout (from rfdetr source):
  dataset_dir/
    train/
      _annotations.coco.json
      images/
    valid/
      _annotations.coco.json
      images/

PCB setup:
  - 9 classes (SH, SP, SC, OP, MB, HB, CS, CFO, BMFO)
  - 226x226 source, train 11972 imgs, val 2051 imgs
  - YOLO txt labels

Strategy:
  - Convert YOLO -> COCO once (real copy, no symlinks; ~1.8GB, ~5-10 min)
  - RF-DETR-Small 30ep (smaller than D-FINE's 100ep; RF-DETR converges faster)
  - lr 1e-4, batch 4, accum 4 (total 16) — RF-DETR recommended
  - tensorboard=False (Windows bug)
"""

import argparse
import json
import shutil
import sys
import time
from pathlib import Path

import yaml
from PIL import Image
import logging

logger = logging.getLogger(__name__)
ROOT = Path(__file__).resolve().parent.parent.parent

PCB_CLASSES = ["SH", "SP", "SC", "OP", "MB", "HB", "CS", "CFO", "BMFO"]

def yolo_to_coco_dataset(src_yaml: str, out_dir: str, split: str, split_name: str):
    """Convert YOLO-format dataset to RF-DETR-expected COCO layout.

    For 'train' split: writes out_dir/train/_annotations.coco.json + images/
    For 'val' split:   writes out_dir/valid/_annotations.coco.json + images/
    """
    src_yaml_p = Path(src_yaml)
    with open(src_yaml_p, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    out = Path(out_dir)
    img_dir = out / split_name / "images"
    img_dir.mkdir(parents=True, exist_ok=True)
    ann_path = out / split_name / "_annotations.coco.json"

    if split == "train":
        train_txt = ROOT / cfg["train"]
        with open(train_txt, encoding="utf-8", errors="replace") as f:
            img_paths = [ln.strip() for ln in f if ln.strip()]
    else:
        val_dir = Path(cfg["val"])
        img_paths = [str(p) for p in sorted(val_dir.glob("*.jpg")) + sorted(val_dir.glob("*.png"))]

    coco = {"images": [], "annotations": [], "categories": []}
    for i, n in enumerate(PCB_CLASSES):
        coco["categories"].append({"id": i + 1, "name": n})  # COCO category_id is 1-based
    ann_id = 0
    for img_id, img_path in enumerate(img_paths):
        img_path = Path(img_path)
        if not img_path.exists():
            logger.info(f"[skip] {img_path} not found")
            continue
        with Image.open(img_path) as im:
            iw, ih = im.size
        # Real copy (Windows user mode doesn't allow symlinks).
        link_path = img_dir / img_path.name
        if not link_path.exists():
            shutil.copy(str(img_path), str(link_path))
        coco["images"].append({
            "id": img_id,
            "file_name": img_path.name,
            "width": iw, "height": ih,
        })
        if "images" in img_path.parts:
            parts = list(img_path.parts)
            parts[parts.index("images")] = "labels"
            lab_path = Path(*parts).with_suffix(".txt")
        else:
            lab_path = img_path.with_suffix(".txt")
        if not lab_path.exists():
            continue
        for line in lab_path.read_text(encoding="utf-8", errors="replace").splitlines():
            line = line.strip()
            if not line:
                continue
            parts = line.split()
            cls = int(parts[0])
            cx, cy, w, h = map(float, parts[1:5])
            x1 = (cx - w / 2) * iw
            y1 = (cy - h / 2) * ih
            bw = w * iw
            bh = h * ih
            coco["annotations"].append({
                "id": ann_id, "image_id": img_id,
                "category_id": cls + 1,
                "bbox": [x1, y1, bw, bh],
                "area": bw * bh, "iscrowd": 0,
            })
            ann_id += 1

    ann_path.write_text(json.dumps(coco, indent=2), encoding="utf-8")
    logger.info(f"[convert] {split_name}: {len(coco['images'])} imgs, {len(coco['annotations'])} boxes -> {ann_path}")

def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--data", default=str(ROOT / "DsPCBSD+_aug" / ".resolved.yaml"))
    p.add_argument("--out-dataset-dir", default=str(ROOT / "DsPCBSD+_coco_rfdetr"))
    p.add_argument("--model", default="RFDETRSmall", choices=["RFDETRNano", "RFDETRSmall", "RFDETRMedium", "RFDETRLarge"])
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--batch", type=int, default=4)
    p.add_argument("--grad-accum", type=int, default=4)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--resolution", type=int, default=512, help="input resolution (704 for L default, 512 for 2x speed)")
    p.add_argument("--resume", type=str, default=None, help="path to last.ckpt to resume training")
    p.add_argument("--name", default="rfdetr_s_pcb_v1")
    args = p.parse_args()

    out_ds = Path(args.out_dataset_dir)
    if not (out_ds / "train" / "_annotations.coco.json").exists():
        logger.info(f"[setup] building COCO train set ...")
        yolo_to_coco_dataset(args.data, str(out_ds), "train", "train")
    if not (out_ds / "valid" / "_annotations.coco.json").exists():
        logger.info(f"[setup] building COCO valid set ...")
        yolo_to_coco_dataset(args.data, str(out_ds), "val", "valid")

    logger.info(f"[train] instantiating {args.model} ...")
    rfdetr_module = __import__("rfdetr", fromlist=[args.model])
    ModelCls = getattr(rfdetr_module, args.model)
    rfdetr_inst = ModelCls()
    out_dir = ROOT / "runs" / "rfdetr" / args.name
    out_dir.mkdir(parents=True, exist_ok=True)
    rfdetr_inst.train(
        dataset_dir=str(out_ds),
        epochs=args.epochs,
        batch_size=args.batch,
        grad_accum_steps=args.grad_accum,
        lr=args.lr,
        output_dir=str(out_dir),
        tensorboard=False,
        wandb=False,
        progress_bar="tqdm",  # avoid rich on Windows (cp950 crash)
        resolution=args.resolution,  # 704 (default L) or 512 (faster) or 384 (smallest)
        resume=args.resume,  # path to last.ckpt to resume training
    )
    logger.info(f"[train] done -> {out_dir}")

if __name__ == "__main__":
    main()
