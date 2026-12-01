"""Evaluate SOTA model on 500-image val sample: recall, precision, FP, FN.

Uses YOLO-format labels from data/raw/DsPCBSD+/Data_YOLO/labels/val/.
Runs infer.py logic on N images, then computes class-aware metrics.

Usage:
  cd inference/infer && python eval_500.py
"""
import json
import random
import sys
import time
from collections import defaultdict
from pathlib import Path

import torch
from PIL import Image

# Standalone imports from infer.py — works when run directly (script dir on sys.path[0])
from infer import load_model, PCB_CLASSES, CLASS_COLORS
import logging

logger = logging.getLogger(__name__)
# Paths
PROJECT = Path(__file__).resolve().parents[2]  # inference/infer/ -> repo root
VAL_IMG_DIR = PROJECT / "data" / "raw" / "DsPCBSD+" / "Data_YOLO" / "images" / "val"
VAL_LBL_DIR = PROJECT / "data" / "raw" / "DsPCBSD+" / "Data_YOLO" / "labels" / "val"
WEIGHTS = PROJECT / "results" / "rfdetr" / "rfdetr_l_640_v11a_lrl" / "checkpoint_best_ema.pth"

# IoU threshold for TP match
IOU_THRESH = 0.5
N_SAMPLES = 500
CONFIDENCE = 0.3
SEED = 42
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# Grid sweep (overridden via CLI)
CONF_GRID = [0.1, 0.3, 0.5]
IOU_GRID = [0.3, 0.5]

def yolo_to_xyxy(cls_id, cx, cy, w, h, iw, ih):
    """Convert YOLO format (cls, cx, cy, w, h normalized) to (cls, x1, y1, x2, y2) absolute."""
    x1 = (cx - w / 2) * iw
    y1 = (cy - h / 2) * ih
    x2 = (cx + w / 2) * iw
    y2 = (cy + h / 2) * ih
    return cls_id, x1, y1, x2, y2

def compute_iou(box1, box2):
    """box: (x1, y1, x2, y2)"""
    x1 = max(box1[0], box2[0])
    y1 = max(box1[1], box2[1])
    x2 = min(box1[2], box2[2])
    y2 = min(box1[3], box2[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    area1 = (box1[2] - box1[0]) * (box1[3] - box1[1])
    area2 = (box2[2] - box2[0]) * (box2[3] - box2[1])
    union = area1 + area2 - inter
    return inter / union if union > 0 else 0

def load_gt(img_path: Path):
    """Load YOLO format GT for an image. Returns list of (cls_id, x1, y1, x2, y2)."""
    lbl_path = VAL_LBL_DIR / f"{img_path.stem}.txt"
    if not lbl_path.exists():
        return [], (0, 0)
    with Image.open(img_path) as im:
        iw, ih = im.size
    gts = []
    for line in lbl_path.read_text(encoding="utf-8", errors="replace").strip().splitlines():
        if not line.strip():
            continue
        parts = line.split()
        cls_id = int(parts[0])
        cx, cy, w, h = map(float, parts[1:5])
        gts.append(yolo_to_xyxy(cls_id, cx, cy, w, h, iw, ih))
    return gts, (iw, ih)

def run_predictions(model, sampled, device):
    """Run model.predict on all sampled images, return (gt_lists, pred_lists) per image."""
    all_gts = []
    all_preds = []
    for i, img_path in enumerate(sampled):
        if i % 50 == 0:
            logger.info(f"[eval] {i}/{len(sampled)}: {img_path.name}")
        gts, _ = load_gt(img_path)
        all_gts.append(gts)
        result = model.predict(str(img_path), confidence=0.0, device=device)  # conf=0; filter later
        preds = []
        if not result.is_empty():
            for j in range(len(result)):
                cls_id = int(result.class_id[j])
                x1, y1, x2, y2 = result.xyxy[j].tolist()
                score = float(result.confidence[j])
                preds.append((cls_id, x1, y1, x2, y2, score))
        all_preds.append(preds)
    return all_gts, all_preds

def evaluate(gts_per_img, preds_per_img, conf_thresh, iou_thresh):
    """Compute TP/FP/FN per class with given thresholds. pred already has scores."""
    tp = defaultdict(int); fp = defaultdict(int); fn = defaultdict(int)
    total_gt = defaultdict(int); total_pred = defaultdict(int)
    for gts, preds in zip(gts_per_img, preds_per_img):
        for cls, *_ in gts:
            total_gt[cls] += 1
        # Filter by conf
        filtered = [p for p in preds if p[5] >= conf_thresh]
        for cls, *_ in filtered:
            total_pred[cls] += 1
        # Greedy IoU match per class
        gt_matched = [False] * len(gts)
        for pi in sorted(range(len(filtered)), key=lambda x: -filtered[x][5]):
            cls_id, x1, y1, x2, y2, score = filtered[pi]
            best_iou = 0.0; best_gi = -1
            for gi, (gcls, gx1, gy1, gx2, gy2) in enumerate(gts):
                if gt_matched[gi] or gcls != cls_id:
                    continue
                iou = compute_iou((x1, y1, x2, y2), (gx1, gy1, gx2, gy2))
                if iou > best_iou:
                    best_iou = iou; best_gi = gi
            if best_iou >= iou_thresh and best_gi >= 0:
                tp[cls_id] += 1; gt_matched[best_gi] = True
            else:
                fp[cls_id] += 1
        for gi, matched in enumerate(gt_matched):
            if not matched:
                fn[gts[gi][0]] += 1
    return tp, fp, fn, total_gt, total_pred

def main():
    # Sample N images (deterministic, shared across all configs)
    all_imgs = sorted(VAL_IMG_DIR.glob("*.jpg")) + sorted(VAL_IMG_DIR.glob("*.png"))
    logger.info(f"[eval] Total val images: {len(all_imgs)}")
    rng = random.Random(SEED)
    sampled = rng.sample(all_imgs, min(N_SAMPLES, len(all_imgs)))
    logger.info(f"[eval] Sampled {len(sampled)} images (seed={SEED})")

    # Load model once
    model = load_model(str(WEIGHTS), DEVICE)

    # Run predictions once (with conf=0)
    logger.info(f"\n[eval] Running predictions (conf=0, will filter at evaluation time)...")
    t0 = time.time()
    gts_per_img, preds_per_img = run_predictions(model, sampled, DEVICE)
    logger.info(f"[eval] Predictions done in {time.time()-t0:.1f}s\n")

    # Grid sweep: conf × iou
    logger.info("=" * 100)
    logger.info(f"GRID SWEEP: conf in {CONF_GRID}, iou in {IOU_GRID} ({len(CONF_GRID) * len(IOU_GRID)} configs)")
    logger.info("=" * 100)
    results = []
    for conf_t in CONF_GRID:
        for iou_t in IOU_GRID:
            tp, fp, fn, total_gt, total_pred = evaluate(gts_per_img, preds_per_img, conf_t, iou_t)
            g_total = sum(total_gt.values())
            p_total = sum(total_pred.values())
            t_total = sum(tp.values()); f_total = sum(fp.values()); n_total = sum(fn.values())
            rec = t_total / g_total if g_total > 0 else 0
            prec = t_total / p_total if p_total > 0 else 0
            f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0
            results.append((conf_t, iou_t, rec, prec, f1, t_total, f_total, n_total, p_total))
            logger.info(f"conf={conf_t:.2f}  iou={iou_t:.2f}  →  Recall={rec:.4f}  Precision={prec:.4f}  F1={f1:.4f}  (TP={t_total} FP={f_total} FN={n_total} | GT={g_total} Pred={p_total})")

    logger.info("\n" + "=" * 100)
    logger.info("Pareto summary (Recall vs Precision)")
    logger.info("=" * 100)
    logger.info(f"{'conf':<8}{'iou':<8}{'Recall':<10}{'Precision':<12}{'F1':<10}{'TP':<6}{'FP':<6}{'FN':<6}")
    for conf_t, iou_t, rec, prec, f1, t, f, n, p in results:
        logger.info(f"{conf_t:<8.2f}{iou_t:<8.2f}{rec:<10.4f}{prec:<12.4f}{f1:<10.4f}{t:<6}{f:<6}{n:<6}")

if __name__ == "__main__":
    main()
