"""Convert YOLO format + train.txt to COCO format.

Reads train.txt (absolute paths), locates corresponding YOLO labels,
and produces a COCO-format directory with symlinks (fallback to copy).

Output:
    DsPCBSD+_coco/
    ├── train/        (symlinks to all 11972 images)
    ├── val/          (symlinks to 2051 val images)
    └── annotations/
        ├── instances_train.json
        └── instances_val.json

Usage:
    python scripts/yolo2coco.py
    python scripts/yolo2coco.py --dry-run
    python scripts/yolo2coco.py --copy-only   # skip symlink, always copy
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
import time
from datetime import datetime
from pathlib import Path
import logging

logger = logging.getLogger(__name__)
# ---------- config ----------
ROOT = Path(__file__).resolve().parent.parent.parent

TRAIN_TXT = ROOT / "DsPCBSD+_aug" / "train.txt"
VAL_IMG_DIR = ROOT / "DsPCBSD+" / "Data_YOLO" / "images" / "val"
VAL_LBL_DIR = ROOT / "DsPCBSD+" / "Data_YOLO" / "labels" / "val"

# Label dirs searched per-image (order matters: first match wins)
ORIG_LBL_DIR = ROOT / "DsPCBSD+" / "Data_YOLO" / "labels" / "train"
AUG_LBL_DIR = ROOT / "DsPCBSD+_aug" / "labels" / "train"

OUT_ROOT = ROOT / "DsPCBSD+_coco"
OUT_TRAIN_IMG = OUT_ROOT / "train"
OUT_VAL_IMG = OUT_ROOT / "val"
OUT_ANN = OUT_ROOT / "annotations"

NAMES = ["SH", "SP", "SC", "OP", "MB", "HB", "CS", "CFO", "BMFO"]

# ---------- helpers ----------
def _safe_link(src: Path, dst: Path, copy_only: bool = False) -> bool:
    """Create symlink src -> dst; fallback to copy. Returns True if symlink used."""
    if dst.exists() or dst.is_symlink():
        return True  # already linked
    if not copy_only:
        try:
            os.symlink(str(src), str(dst), target_is_directory=False)
            return True
        except OSError:
            pass
    shutil.copy2(str(src), str(dst))
    return False

def _find_label(img_path: Path) -> Path | None:
    """Locate YOLO label for an image by checking known label dirs."""
    stem = img_path.stem
    for d in (ORIG_LBL_DIR, AUG_LBL_DIR):
        p = d / f"{stem}.txt"
        if p.exists():
            return p
    return None

def _read_yolo(label_path: Path) -> list[tuple[int, float, float, float, float]]:
    """Parse YOLO label file -> [(class_id, cx, cy, w, h), ...]."""
    boxes = []
    if label_path is None or not label_path.exists():
        return boxes
    for line in label_path.read_text(encoding="utf-8").splitlines():
        parts = line.split()
        if len(parts) >= 5:
            try:
                cls_id = int(float(parts[0]))
                cx, cy, w, h = map(float, parts[1:5])
                boxes.append((cls_id, cx, cy, w, h))
            except (ValueError, IndexError):
                continue
    return boxes

def _get_image_size(path: Path) -> tuple[int, int]:
    """Read image width, height without heavy deps (PIL)."""
    try:
        from PIL import Image
        with Image.open(path) as im:
            return im.size  # (w, h)
    except Exception:
        return 226, 226  # known default for this dataset

def _yolo_to_coco(bbox_tuple: tuple, img_w: int, img_h: int) -> dict:
    """Convert one YOLO box to COCO bbox + area."""
    cls_id, cx, cy, w, h = bbox_tuple
    abs_w = w * img_w
    abs_h = h * img_h
    x_min = (cx - w / 2) * img_w
    y_min = (cy - h / 2) * img_h
    # clamp
    x_min = max(0.0, x_min)
    y_min = max(0.0, y_min)
    abs_w = min(abs_w, img_w - x_min)
    abs_h = min(abs_h, img_h - y_min)
    return {
        "bbox": [round(x_min, 2), round(y_min, 2), round(abs_w, 2), round(abs_h, 2)],
        "area": round(abs_w * abs_h, 2),
        "category_id": cls_id,  # D-FINE expects 0-indexed (model outputs 0..num_classes-1)
        "iscrowd": 0,
    }

def _build_coco(images: list[dict], annotations: list[dict], img_id_map: dict) -> dict:
    """Assemble COCO JSON structure."""
    categories = [{"id": i, "name": n, "supercategory": "defect"} for i, n in enumerate(NAMES)]
    return {
        "info": {
            "description": "PCB defect detection (DsPCBSD+)",
            "version": "1.0",
            "year": datetime.now().year,
            "date_created": datetime.now().isoformat(),
        },
        "licenses": [],
        "images": images,
        "annotations": annotations,
        "categories": categories,
    }

# ---------- main ----------
def convert_split(
    img_paths: list[Path],
    label_dir: Path | None,
    out_img_dir: Path,
    copy_only: bool,
    split_name: str,
) -> tuple[list[dict], list[dict], int, int]:
    """Convert one split. Returns (images_meta, annotations, symlink_count, copy_count)."""
    out_img_dir.mkdir(parents=True, exist_ok=True)
    images_meta = []
    annotations = []
    symlink_n = 0
    copy_n = 0
    skipped = 0
    t0 = time.time()
    total = len(img_paths)

    for i, img_path in enumerate(img_paths):
        if (i + 1) % 2000 == 0 or i + 1 == total:
            elapsed = time.time() - t0
            logger.info(f"  [{split_name}] {i+1}/{total}  ({elapsed:.1f}s)")

        if not img_path.exists():
            skipped += 1
            continue

        # resolve label
        if label_dir is not None:
            # val split: label dir known
            lbl = label_dir / f"{img_path.stem}.txt"
        else:
            # train split: search both label dirs
            lbl = _find_label(img_path)

        boxes = _read_yolo(lbl)
        w, h = _get_image_size(img_path)

        # symlink image
        dst = out_img_dir / img_path.name
        used_symlink = _safe_link(img_path, dst, copy_only)
        if used_symlink:
            symlink_n += 1
        else:
            copy_n += 1

        # image metadata
        img_id = len(images_meta) + 1
        images_meta.append({
            "id": img_id,
            "file_name": img_path.name,
            "width": w,
            "height": h,
        })

        # annotations
        for cls_id, cx, cy, bw, bh in boxes:
            if cls_id < 0 or cls_id >= len(NAMES):
                continue  # skip unknown classes
            ann = _yolo_to_coco((cls_id, cx, cy, bw, bh), w, h)
            ann["id"] = len(annotations) + 1
            ann["image_id"] = img_id
            annotations.append(ann)

    if skipped:
        logger.info(f"  [{split_name}] WARNING: {skipped} images not found on disk")
    return images_meta, annotations, symlink_n, copy_n

def main() -> int:
    ap = argparse.ArgumentParser(description="YOLO -> COCO converter")
    ap.add_argument("--dry-run", action="store_true", help="validate inputs only")
    ap.add_argument("--copy-only", action="store_true", help="skip symlinks, copy files")
    args = ap.parse_args()

    logger.info(f"Project root: {ROOT}")
    logger.info(f"Classes: {NAMES}")

    # --- read train.txt ---
    if not TRAIN_TXT.exists():
        logger.info(f"ERROR: {TRAIN_TXT} not found"); return 1
    raw_lines = TRAIN_TXT.read_text(encoding="utf-8").splitlines()
    train_paths = [Path(ln.strip()) for ln in raw_lines if ln.strip()]
    logger.info(f"train.txt: {len(train_paths)} lines")

    # --- val ---
    val_imgs = sorted(VAL_IMG_DIR.glob("*.jpg"))
    logger.info(f"val images: {len(val_imgs)}")

    if args.dry_run:
        # quick existence check
        missing = sum(1 for p in train_paths if not p.exists())
        logger.info(f"[dry-run] train missing: {missing}/{len(train_paths)}")
        logger.info("[dry-run] OK"); return 0

    # --- build output dirs ---
    for d in (OUT_ROOT, OUT_TRAIN_IMG, OUT_VAL_IMG, OUT_ANN):
        d.mkdir(parents=True, exist_ok=True)

    # --- train split ---
    logger.info("Converting train split...")
    t0 = time.time()
    train_imgs, train_anns, tr_symlink, tr_copy = convert_split(
        train_paths, label_dir=None, out_img_dir=OUT_TRAIN_IMG,
        copy_only=args.copy_only, split_name="train",
    )
    dt_train = time.time() - t0

    # --- val split ---
    logger.info("Converting val split...")
    t0 = time.time()
    val_imgs_meta, val_anns, va_symlink, va_copy = convert_split(
        val_imgs, label_dir=VAL_LBL_DIR, out_img_dir=OUT_VAL_IMG,
        copy_only=args.copy_only, split_name="val",
    )
    dt_val = time.time() - t0

    # --- write JSON ---
    for split, imgs, anns in [
        ("train", train_imgs, train_anns),
        ("val", val_imgs_meta, val_anns),
    ]:
        coco = _build_coco(imgs, anns, {})
        out = OUT_ANN / f"instances_{split}.json"
        out.write_text(json.dumps(coco, ensure_ascii=False, indent=2), encoding="utf-8")
        logger.info(f"Wrote {out}  ({len(imgs)} images, {len(anns)} annotations)")

    # --- summary ---
    total_anns = len(train_anns) + len(val_anns)
    logger.info(f"\n=== Summary ===")
    logger.info(f"Train: {len(train_imgs)} images, {len(train_anns)} annotations ({dt_train:.1f}s)")
    logger.info(f"Val:   {len(val_imgs_meta)} images, {len(val_anns)} annotations ({dt_val:.1f}s)")
    logger.info(f"Total: {len(train_imgs)+len(val_imgs_meta)} images, {total_anns} annotations")
    logger.info(f"Links: {tr_symlink+va_symlink} symlinks, {tr_copy+va_copy} copies")
    logger.info(f"Output: {OUT_ROOT}")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
