"""SAHI (Slicing Aided Hyper Inference) evaluator for PCB Detect (2026-07-29).

SAHI slices a high-res image into overlapping sub-images, runs detection on each
slice, then merges via NMS. For tiny defects, this can boost recall +5-15%.
PCB source images are 226x226 — slicing to 112x112 (4 slices) gives each
defect >2 chances of being detected.

The previous archive rationale (PCB too small for SAHI) was based on imgsz scaling,
not on slicing. This script tests if SAHI *slicing* actually helps PCB.

Usage:
  python scripts/eval_sahi.py --weights runs/detect/yolo26x_baseline/weights/best.pt \\
      --slice-size 112 --overlap 0.2 --name sahi_baseline
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image
import logging

logger = logging.getLogger(__name__)
ROOT = Path(__file__).resolve().parent.parent.parent

def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--weights", required=True)
    p.add_argument("--data", default=str(ROOT / "DsPCBSD+_aug" / ".resolved.yaml"))
    p.add_argument("--imgsz", type=int, default=640, help="model inference size per slice")
    p.add_argument("--slice-size", type=int, default=112, help="SAHI slice size in pixels")
    p.add_argument("--overlap", type=float, default=0.2, help="SAHI slice overlap ratio (0-1)")
    p.add_argument("--conf", type=float, default=0.001)
    p.add_argument("--batch", type=int, default=8, help="slices per batch (model inf)")
    p.add_argument("--max-imgs", type=int, default=None, help="limit val imgs for quick test (e.g. 100)")
    p.add_argument("--standard-pred", action="store_true", help="also predict on full image (combine with slice preds)")
    p.add_argument("--name", required=True)
    args = p.parse_args()

    # Validate SAHI
    try:
        from sahi import AutoDetectionModel
        from sahi.predict import get_sliced_prediction
    except ImportError:
        logger.info("[err] sahi not installed. pip install sahi")
        sys.exit(1)

    import yaml
    with open(args.data, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    val_dir = Path(cfg["val"])
    label_dir = val_dir.parent.parent / "labels" / val_dir.name
    img_files = sorted(val_dir.glob("*.jpg")) + sorted(val_dir.glob("*.png"))
    if args.max_imgs:
        img_files = img_files[:args.max_imgs]
    logger.info(f"[sahi] val={len(img_files)} imgs, slice={args.slice_size} overlap={args.overlap}")

    logger.info(f"[load] {args.weights}")
    det_model = AutoDetectionModel.from_pretrained(
        model_type="yolov8",
        model_path=args.weights,
        confidence_threshold=args.conf,
        device="cuda",
    )
    logger.info(f"[load] model loaded")

    # Run SAHI sliced prediction per image
    all_preds = {}  # img_path -> list of (xyxy, conf, cls)
    t0 = time.time()
    for i, img_path in enumerate(img_files):
        try:
            result = get_sliced_prediction(
                image=str(img_path),
                detection_model=det_model,
                slice_height=args.slice_size,
                slice_width=args.slice_size,
                overlap_height_ratio=args.overlap,
                overlap_width_ratio=args.overlap,
                perform_standard_pred=args.standard_pred,  # also predict on full image
                postprocess_type="NMS",
                postprocess_match_threshold=0.5,
                postprocess_class_agnostic=False,
                verbose=0,
            )
            for pred in result.object_prediction_list:
                bbox = pred.bbox  # [x_min, y_min, x_max, y_max] in original-image pixel coords
                all_preds[str(Path(img_path).resolve())] = all_preds.get(str(Path(img_path).resolve()), [])
                all_preds[str(Path(img_path).resolve())].append({
                    "box": [bbox.minx, bbox.miny, bbox.maxx, bbox.maxy],
                    "score": float(pred.score.value),
                    "cls": int(pred.category.id),
                })
        except Exception as e:
            logger.info(f"[warn] {img_path.name}: {e}")
        if (i + 1) % 20 == 0:
            elapsed = time.time() - t0
            eta = elapsed / (i + 1) * (len(img_files) - i - 1)
            logger.info(f"  [sahi] {i+1}/{len(img_files)} elapsed={elapsed:.1f}s ETA={eta:.1f}s")

    n_preds = sum(len(v) for v in all_preds.values())
    logger.info(f"[sahi] {n_preds} total predictions across {len(all_preds)} imgs")

    # Build COCO GT and run pycocotools eval
    try:
        from pycocotools.coco import COCO
        from pycocotools.cocoeval import COCOeval
    except ImportError:
        logger.info("[err] pycocotools not installed")
        sys.exit(1)

    PCB_CLASSES = ["SH", "SP", "SC", "OP", "MB", "HB", "CS", "CFO", "BMFO"]
    coco_gt = {"images": [], "annotations": [], "categories": []}
    for i, n in enumerate(PCB_CLASSES):
        coco_gt["categories"].append({"id": i, "name": n})
    ann_id = 0
    for img_id, img_path in enumerate(img_files):
        with Image.open(img_path) as im:
            iw, ih = im.size
        coco_gt["images"].append({"id": img_id, "file_name": img_path.name, "width": iw, "height": ih})
        lab = label_dir / f"{img_path.stem}.txt"
        if not lab.exists():
            continue
        for line in lab.read_text(encoding="utf-8", errors="replace").strip().splitlines():
            if not line.strip():
                continue
            parts = line.split()
            cls = int(parts[0])
            cx, cy, w, h = map(float, parts[1:5])
            x1 = (cx - w / 2) * iw
            y1 = (cy - h / 2) * ih
            bw = w * iw
            bh = h * ih
            coco_gt["annotations"].append({
                "id": ann_id, "image_id": img_id, "category_id": cls,
                "bbox": [x1, y1, bw, bh], "area": bw * bh, "iscrowd": 0,
            })
            ann_id += 1

    # Convert all_preds to COCO format
    coco_preds = []
    # Build path -> img_id map
    path_to_id = {str(Path(p).resolve()): i for i, p in enumerate(img_files)}
    for path, preds in all_preds.items():
        img_id = path_to_id.get(path)
        if img_id is None:
            continue
        with Image.open(path) as im:
            iw, ih = im.size
        for p_ in preds:
            x1, y1, x2, y2 = p_["box"]
            coco_preds.append({
                "image_id": img_id, "category_id": p_["cls"],
                "bbox": [x1, y1, x2 - x1, y2 - y1], "score": p_["score"],
            })

    import tempfile
    gt_file = tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False, encoding="utf-8")
    json.dump(coco_gt, gt_file); gt_file.close()
    pred_file = tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False, encoding="utf-8")
    json.dump(coco_preds, pred_file); pred_file.close()

    coco = COCO(gt_file.name)
    coco_pred = coco.loadRes(pred_file.name)
    e = COCOeval(coco, coco_pred, "bbox")
    e.evaluate()
    e.accumulate()
    logger.info("[sahi] COCOeval results:")
    e.summarize()

    stats = e.stats
    out = {
        "name": args.name, "weights": args.weights,
        "slice_size": args.slice_size, "overlap": args.overlap,
        "n_imgs": len(img_files), "n_preds": len(coco_preds),
        "mAP50_95": float(stats[0]), "mAP50": float(stats[1]), "mAP75": float(stats[2]),
        "AP_small": float(stats[3]), "AP_medium": float(stats[4]), "AP_large": float(stats[5]),
        "AR1": float(stats[6]), "AR10": float(stats[7]), "AR100": float(stats[8]),
        "baseline_mAP50_95_for_ref": 0.4896,
    }
    out_dir = Path(f"runs/detect/{args.name}")
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "summary.json").write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    logger.info("=" * 60)
    logger.info(f"  SAHI mAP50-95 = {out['mAP50_95']:.4f}   (YOLO26x baseline=0.4896)")
    logger.info(f"  delta = {out['mAP50_95'] - 0.4896:+.4f}")
    logger.info(f"  summary -> {out_dir / 'summary.json'}")
    logger.info("=" * 60)

if __name__ == "__main__":
    main()
