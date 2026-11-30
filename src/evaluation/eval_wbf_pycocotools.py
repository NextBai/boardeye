"""TRUE WBF mAP via pycocotools (2026-07-29).

Replaces the buggy eval_wbf_ensemble.py. Uses COCO format + pycocotools for
authoritative mAP. Predicts at conf=0.001 from each model, fuses via WBF,
writes COCO JSON, runs COCOeval.

Usage:
  python scripts/eval_wbf_pycocotools.py --weights w1.pt w2.pt --name wbf
"""

import argparse
import json
import sys
import tempfile
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from PIL import Image
import logging

logger = logging.getLogger(__name__)
ROOT = Path(__file__).resolve().parent.parent.parent

PCB_CLASSES = ["SH", "SP", "SC", "OP", "MB", "HB", "CS", "CFO", "BMFO"]

def build_coco_gt(val_dir: Path):
    label_dir = val_dir.parent.parent / "labels" / val_dir.name
    img_files = sorted(val_dir.glob("*.jpg")) + sorted(val_dir.glob("*.png"))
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
    return coco_gt, img_files

def predict_yolo_to_coco(weights: str, img_files: list, imgsz: int, conf: float, iou_nms: float, batch: int, device: int = 0):
    from ultralytics import YOLO
    m = YOLO(weights)
    n = len(img_files)
    preds = []
    t0 = time.time()
    for i in range(0, n, batch):
        chunk = [str(p) for p in img_files[i:i + batch]]
        r = m.predict(chunk, imgsz=imgsz, conf=conf, iou=iou_nms, device=device, verbose=False, augment=False)
        for j, res in enumerate(r):
            img_id = i + j
            if res.boxes is None or len(res.boxes) == 0:
                continue
            iw, ih = Image.open(chunk[j]).size
            xyxy = res.boxes.xyxy.cpu().numpy()
            confs = res.boxes.conf.cpu().numpy()
            clss = res.boxes.cls.cpu().numpy().astype(int)
            for box, score, lbl in zip(xyxy, confs, clss):
                x1, y1, x2, y2 = box.tolist()
                preds.append({
                    "image_id": img_id, "category_id": int(lbl),
                    "bbox": [x1, y1, x2 - x1, y2 - y1], "score": float(score),
                })
        elapsed = time.time() - t0
        done = min(i + batch, n)
        eta = elapsed / done * (n - done) if done else 0
        logger.info(f"  [{weights.split('/')[-3]}] {done}/{n}  elapsed={elapsed:.1f}s  ETA={eta:.1f}s")
    del m
    torch.cuda.empty_cache()
    return preds

def wbf_fuse_coco(per_model_preds: list[list[dict]], img_files: list, wbf_iou: float = 0.55, wbf_skip: float = 0.001, weights=None) -> list[dict]:
    from ensemble_boxes import weighted_boxes_fusion
    n = len(img_files)
    fused = []
    for img_id in range(n):
        boxes_per_model, scores_per_model, labels_per_model = [], [], []
        iw, ih = Image.open(str(img_files[img_id])).size
        for preds in per_model_preds:
            ps = [p for p in preds if p["image_id"] == img_id]
            if not ps:
                boxes_per_model.append([])
                scores_per_model.append([])
                labels_per_model.append([])
                continue
            boxes_per_model.append([[p["bbox"][0] / iw, p["bbox"][1] / ih,
                                     (p["bbox"][0] + p["bbox"][2]) / iw,
                                     (p["bbox"][1] + p["bbox"][3]) / ih] for p in ps])
            scores_per_model.append([p["score"] for p in ps])
            labels_per_model.append([p["category_id"] for p in ps])
        bb, ss, ll = weighted_boxes_fusion(
            boxes_per_model, scores_per_model, labels_per_model,
            iou_thr=wbf_iou, skip_box_thr=wbf_skip, weights=weights,
        )
        for b, s, l in zip(bb, ss, ll):
            x1n, y1n, x2n, y2n = b.tolist()
            x1, y1 = x1n * iw, y1n * ih
            x2, y2 = x2n * iw, y2n * ih
            fused.append({
                "image_id": img_id, "category_id": int(l),
                "bbox": [x1, y1, x2 - x1, y2 - y1], "score": float(s),
            })
    return fused

def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--weights", nargs="+", required=True)
    p.add_argument("--data", default=str(ROOT / "DsPCBSD+_aug" / ".resolved.yaml"))
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--conf", type=float, default=0.001)
    p.add_argument("--iou-nms", type=float, default=0.7)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--wbf-iou", type=float, default=0.55)
    p.add_argument("--wbf-skip", type=float, default=0.001)
    p.add_argument("--model-weights", type=float, nargs="+", default=None,
                   help="per-model WBF weights (default: equal)")
    p.add_argument("--name", required=True)
    args = p.parse_args()

    import yaml
    with open(args.data, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    val_dir = Path(cfg["val"])
    logger.info(f"[wbf] val={val_dir}, models={args.weights}")

    logger.info("[gt] building COCO GT ...")
    coco_gt, img_files = build_coco_gt(val_dir)
    logger.info(f"[gt] {len(coco_gt['images'])} imgs, {len(coco_gt['annotations'])} boxes")

    # Per-model predictions
    per_model_preds = []
    for w in args.weights:
        logger.info(f"[pred] {w}")
        preds = predict_yolo_to_coco(w, img_files, args.imgsz, args.conf, args.iou_nms, args.batch)
        logger.info(f"[pred] {w}: {len(preds)} raw predictions")
        per_model_preds.append(preds)

    # WBF fuse
    weights = args.model_weights
    logger.info(f"[wbf] fusing {len(per_model_preds)} models (iou={args.wbf_iou}, skip={args.wbf_skip}, weights={weights}) ...")
    fused = wbf_fuse_coco(per_model_preds, img_files, args.wbf_iou, args.wbf_skip, weights)
    logger.info(f"[wbf] {len(fused)} fused predictions")

    # COCO eval
    try:
        from pycocotools.coco import COCO
        from pycocotools.cocoeval import COCOeval
    except ImportError:
        logger.info("[err] pycocotools not installed")
        sys.exit(1)
    gt_file = tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False, encoding="utf-8")
    json.dump(coco_gt, gt_file); gt_file.close()
    pred_file = tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False, encoding="utf-8")
    json.dump(fused, pred_file); pred_file.close()

    coco = COCO(gt_file.name)
    coco_pred = coco.loadRes(pred_file.name)
    e = COCOeval(coco, coco_pred, "bbox")
    e.evaluate()
    e.accumulate()
    e.summarize()

    stats = e.stats
    out = {
        "name": args.name,
        "n_models": len(args.weights),
        "weights": args.weights,
        "n_imgs": len(coco_gt["images"]),
        "n_fused_preds": len(fused),
        "mAP50_95": float(stats[0]), "mAP50": float(stats[1]), "mAP75": float(stats[2]),
        "AP_small": float(stats[3]), "AP_medium": float(stats[4]), "AP_large": float(stats[5]),
        "AR1": float(stats[6]), "AR10": float(stats[7]), "AR100": float(stats[8]),
        "baseline_mAP50_95_for_ref": 0.4896,
    }
    out_dir = Path(f"runs/detect/{args.name}")
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "summary.json").write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    logger.info("=" * 60)
    logger.info(f"  mAP50-95 = {out['mAP50_95']:.4f}   (YOLO26x baseline=0.4896)")
    logger.info(f"  mAP50    = {out['mAP50']:.4f}")
    logger.info(f"  mAP75    = {out['mAP75']:.4f}")
    logger.info(f"  AP_small={out['AP_small']:.4f}  AP_medium={out['AP_medium']:.4f}  AP_large={out['AP_large']:.4f}")
    logger.info(f"  delta vs YOLO26x: {out['mAP50_95'] - 0.4896:+.4f}")
    logger.info(f"  summary -> {out_dir / 'summary.json'}")
    logger.info("=" * 60)

if __name__ == "__main__":
    main()
