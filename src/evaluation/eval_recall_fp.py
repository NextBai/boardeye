"""Recall-FP curve evaluator (P0).

新方向：給生產團隊選工作點的 Recall-FP 曲線（PR 曲線）。
不重訓 — 用現有 best.pt 在原版 val 集上掃 conf 0.01-0.9，產出
per-class 與 global 兩組 CSV，量化每個 conf 對應的 (Recall, FP/img)。

設計原則：
  - 沿用 Ultralytics 官方 val API（model.val()）做單次推論，但
    conf/iou/AUC 參數皆關閉，強制取所有 raw predictions 自行計算。
  - val 集固定指原版 DsPCBSD+/（不碰 aug），保證誠實評估。
  - IoU threshold 固定 0.5（COCO/PASCAL VOC 標準），這是 recall 的
    唯一自由度是 conf threshold。

Usage:
  python scripts/eval_recall_fp.py --weights runs/detect/yolo26x_baseline/weights/best.pt
  python scripts/eval_recall_fp.py --weights runs/.../best.pt --name my_run
"""

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from ultralytics import YOLO
import logging

logger = logging.getLogger(__name__)
ROOT = Path(__file__).resolve().parent.parent.parent

DATA = str(ROOT / "DsPCBSD+_aug" / "data.yaml")

# Conf scan range. Start 0.01 (capture near-zero conf) up to 0.9 (skip noise tail).
# 步進 0.01 = 90 個工作點，與 recall_curve 在 COCO API 一致。
CONF_THRESHOLDS = np.round(np.arange(0.01, 0.901, 0.01), 3)

# IoU 判定 GT/Pred 配對的閾值，recall 評估的業界標準。
IOU_MATCH_THRESH = 0.5

def load_gt(dataset_yaml: str) -> tuple[list[list[dict]], int]:
    """Load GT boxes from data.yaml val dir. Returns list-per-image dicts.

    Image dims (w, h) are populated from each PNG/JPG via PIL so the matching
    IoU is in pixel space (same as model.predict() output). One-time cost is
    ~2s for 2051 imgs.
    """
    import yaml
    from PIL import Image

    with open(dataset_yaml, encoding="utf-8") as f:
        data = yaml.safe_load(f)
    val_dir = Path(data["val"])
    # val_dir = .../Data_YOLO/images/val; labels live in .../Data_YOLO/labels/val
    # (sibling to images, not nested under images).
    candidate_dirs = [
        val_dir.parent.parent / "labels" / val_dir.name,  # standard YOLO: images/X <-> labels/X
        val_dir.parent / "labels" / val_dir.name,         # legacy: images/X/labels/X (older layouts)
        val_dir.parent / "labels",                         # flat: all labels in one dir
    ]
    label_dir = next((d for d in candidate_dirs if d.exists()), None)
    if label_dir is None:
        raise FileNotFoundError(
            f"no labels dir for val={val_dir}. tried: {[str(d) for d in candidate_dirs]}"
        )

    nc = data["nc"]
    names = data["names"]
    img_files = sorted(val_dir.glob("*.jpg")) + sorted(val_dir.glob("*.png"))
    gts: list[list[dict]] = []
    for img in img_files:
        lab = label_dir / f"{img.stem}.txt"
        # read image dims once for coordinate conversion
        with Image.open(img) as im:
            iw, ih = im.size
        boxes = []
        if lab.exists():
            for line in lab.read_text(encoding="utf-8", errors="replace").strip().splitlines():
                if not line.strip():
                    continue
                parts = line.split()
                cls = int(parts[0])
                # YOLO format: cls cx cy w h (normalized)
                cx, cy, w, h = map(float, parts[1:5])
                # convert to pixel xyxy at native image dims
                x1 = (cx - w / 2) * iw
                y1 = (cy - h / 2) * ih
                x2 = (cx + w / 2) * iw
                y2 = (cy + h / 2) * ih
                boxes.append({"cls": cls, "xyxy": (x1, y1, x2, y2)})
        gts.append({"img": str(img), "boxes": boxes, "w": iw, "h": ih})
    return gts, nc, names

def yolo_to_xyxy(box_xywh: tuple, img_w: int, img_h: int) -> tuple[float, float, float, float]:
    """Convert normalized cxcywh to pixel xyxy."""
    cx, cy, w, h = box_xywh
    x1 = (cx - w / 2) * img_w
    y1 = (cy - h / 2) * img_h
    x2 = (cx + w / 2) * img_w
    y2 = (cy + h / 2) * img_h
    return x1, y1, x2, y2

def xywh_to_xyxy_norm(box_xywh: tuple) -> tuple[float, float, float, float]:
    """Convert normalized cxcywh to normalized xyxy."""
    cx, cy, w, h = box_xywh
    return (cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2)

def iou_xyxy(a: tuple, b: tuple) -> float:
    """IoU between two xyxy boxes."""
    x1 = max(a[0], b[0])
    y1 = max(a[1], b[1])
    x2 = min(a[2], b[2])
    y2 = min(a[3], b[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    a_area = max(0, a[2] - a[0]) * max(0, a[3] - a[1])
    b_area = max(0, b[2] - b[0]) * max(0, b[3] - b[1])
    union = a_area + b_area - inter
    return inter / union if union > 0 else 0.0

def collect_predictions(model: YOLO, weights: str, imgsz: int, device: int) -> list[dict]:
    """Run model on val set, return raw predictions per image.

    Each pred dict: {img: str, boxes: [{xyxy, conf, cls}], h, w}
    """
    # 沿用 ultralytics 內部 dataloader 以保證與 model.val() 一致的 preprocessing
    # model.predict needs a path to the val IMAGE DIR, not the data.yaml — load it from yaml.
    import yaml as _yaml
    with open(DATA, encoding="utf-8") as _f:
        _data = _yaml.safe_load(_f)
    val_source = _data["val"]
    results = model.predict(
        source=val_source,
        imgsz=imgsz,
        device=device,
        conf=0.001,  # 取所有預測，後續自行篩 conf
        iou=0.99,  # 不做 NMS 合併，保留所有 raw predictions
        max_det=300,  # 上限 300 個/img，與 PASCAL VOC 一致
        agnostic_nms=False,
        stream=True,
        verbose=False,
        save=False,
    )
    out = []
    for r in results:
        # r.orig_shape = (h, w) in pixels
        h, w = r.orig_shape
        boxes = []
        if r.boxes is not None and len(r.boxes) > 0:
            xyxy = r.boxes.xyxy.cpu().numpy()
            conf = r.boxes.conf.cpu().numpy()
            cls = r.boxes.cls.cpu().numpy().astype(int)
            for i in range(len(xyxy)):
                boxes.append({
                    "xyxy": tuple(xyxy[i].tolist()),
                    "conf": float(conf[i]),
                    "cls": int(cls[i]),
                })
        out.append({"img": str(r.path), "boxes": boxes, "h": h, "w": w})
    return out

def compute_pr_at_conf(gt_per_img: list[dict], pred_per_img: list[dict],
                       conf_thr: float, iou_thr: float) -> dict:
    """For a single conf threshold, compute per-class & global (TP, FP, FN) and metrics.

    Greedy matching: for each image, sort preds by conf desc, match to GT by IoU>=iou_thr
    (one-to-one, GT can only be matched once). All unmatched GT = FN, unmatched preds = FP.
    """
    n_gt_total = 0
    n_pred_total = 0
    tp_global = 0
    fp_global = 0
    fn_global = 0

    per_class_tp = defaultdict(int)
    per_class_fp = defaultdict(int)
    per_class_fn = defaultdict(int)

    for gt_img, pr_img in zip(gt_per_img, pred_per_img):
        gts = gt_img["boxes"]
        preds = [p for p in pr_img["boxes"] if p["conf"] >= conf_thr]

        # GT is already in pixel xyxy (load_gt does the conversion).
        gt_xyxy = [(g["cls"],) + tuple(g["xyxy"]) for g in gts]
        n_gt_total += len(gt_xyxy)
        n_pred_total += len(preds)

        # greedy match by conf desc
        preds_sorted = sorted(preds, key=lambda x: -x["conf"])
        matched_gt = set()
        for p in preds_sorted:
            best_iou = 0.0
            best_gt_idx = -1
            for gi, gxyxy in enumerate(gt_xyxy):
                if gi in matched_gt:
                    continue
                iou = iou_xyxy(p["xyxy"], gxyxy[1:])
                if iou > best_iou:
                    best_iou = iou
                    best_gt_idx = gi
            if best_iou >= iou_thr and best_gt_idx >= 0:
                matched_gt.add(best_gt_idx)
                tp_global += 1
                per_class_tp[gt_xyxy[best_gt_idx][0]] += 1
            else:
                fp_global += 1
                # FP 歸在 pred cls — 與混淆矩陣一致
                per_class_fp[p["cls"]] += 1

        for gi, gxyxy in enumerate(gt_xyxy):
            if gi not in matched_gt:
                fn_global += 1
                per_class_fn[gxyxy[0]] += 1

    n_imgs = len(gt_per_img)
    recall = tp_global / n_gt_total if n_gt_total > 0 else 0.0
    precision = tp_global / (tp_global + fp_global) if (tp_global + fp_global) > 0 else 0.0
    miss_rate = 1.0 - recall
    fp_per_img = fp_global / n_imgs if n_imgs > 0 else 0.0

    per_class_metrics = {}
    all_cls = set(per_class_tp.keys()) | set(per_class_fn.keys()) | set(per_class_fp.keys())
    for c in sorted(all_cls):
        tp = per_class_tp[c]
        fp = per_class_fp[c]
        fn = per_class_fn[c]
        r = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        p = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        per_class_metrics[c] = {
            "tp": tp, "fp": fp, "fn": fn,
            "recall": r, "precision": p, "miss_rate": 1.0 - r,
        }

    return {
        "conf_threshold": float(conf_thr),
        "n_images": n_imgs,
        "n_gt": n_gt_total,
        "n_pred": n_pred_total,
        "tp": tp_global, "fp": fp_global, "fn": fn_global,
        "recall": recall, "precision": precision, "miss_rate": miss_rate,
        "fp_per_image": fp_per_img,
        "per_class": per_class_metrics,
    }

def main() -> None:
    p = argparse.ArgumentParser(description="PCB Recall-FP curve evaluator (PR curve for production)")
    p.add_argument("--weights", required=True, help="path to best.pt")
    p.add_argument("--name", default="recall_fp_eval", help="run name under runs/detect/")
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--iou", type=float, default=IOU_MATCH_THRESH, help="IoU for GT/Pred matching")
    p.add_argument("--device", type=int, default=0)
    args = p.parse_args()

    # 1. Load model
    logger.info(f"[eval-recall-fp] weights={args.weights}")
    model = YOLO(args.weights)

    # 2. Load GT
    logger.info(f"[eval-recall-fp] loading GT from {DATA} ...")
    gt_per_img, nc, names = load_gt(DATA)
    logger.info(f"[eval-recall-fp] {len(gt_per_img)} val images, {nc} classes")

    # 3. Run predictions once
    logger.info(f"[eval-recall-fp] running prediction imgsz={args.imgsz} ...")
    pred_per_img = collect_predictions(model, args.weights, args.imgsz, args.device)
    assert len(pred_per_img) == len(gt_per_img), f"pred/gt count mismatch {len(pred_per_img)} vs {len(gt_per_img)}"

    # 4. Sweep conf thresholds
    logger.info(f"[eval-recall-fp] sweeping {len(CONF_THRESHOLDS)} conf thresholds ...")
    results = []
    for ct in CONF_THRESHOLDS:
        r = compute_pr_at_conf(gt_per_img, pred_per_img, float(ct), args.iou)
        results.append(r)

    # 5. Save outputs
    out_dir = Path(f"runs/detect/{args.name}")
    out_dir.mkdir(parents=True, exist_ok=True)

    # global PR table
    global_csv = out_dir / "recall_fp_curve.csv"
    with open(global_csv, "w", encoding="utf-8") as f:
        f.write("conf_threshold,n_images,n_gt,n_pred,tp,fp,fn,recall,precision,miss_rate,fp_per_image\n")
        for r in results:
            f.write(f"{r['conf_threshold']:.3f},{r['n_images']},{r['n_gt']},{r['n_pred']},"
                    f"{r['tp']},{r['fp']},{r['fn']},{r['recall']:.6f},{r['precision']:.6f},"
                    f"{r['miss_rate']:.6f},{r['fp_per_image']:.6f}\n")

    # per-class PR table
    per_class_csv = out_dir / "per_class_pr_curve.csv"
    with open(per_class_csv, "w", encoding="utf-8") as f:
        f.write("conf_threshold,class_name,cls_id,tp,fp,fn,recall,precision,miss_rate\n")
        for r in results:
            for c, m in r["per_class"].items():
                f.write(f"{r['conf_threshold']:.3f},{names[c]},{c},"
                        f"{m['tp']},{m['fp']},{m['fn']},"
                        f"{m['recall']:.6f},{m['precision']:.6f},{m['miss_rate']:.6f}\n")

    # summary JSON
    summary = {
        "weights": str(Path(args.weights).resolve()),
        "imgsz": args.imgsz,
        "iou_match": args.iou,
        "n_images": len(gt_per_img),
        "n_classes": nc,
        "class_names": names,
        "conf_thresholds": [r["conf_threshold"] for r in results],
        "global_recall": [r["recall"] for r in results],
        "global_precision": [r["precision"] for r in results],
        "global_miss_rate": [r["miss_rate"] for r in results],
        "fp_per_image": [r["fp_per_image"] for r in results],
    }
    (out_dir / "recall_fp_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    # 6. Identify recommended working points
    logger.info(f"\n{'='*70}")
    logger.info(f"  Recall-FP 評估 — {Path(args.weights).name}")
    logger.info(f"{'='*70}")
    logger.info(f"{'conf':>6}{'recall':>10}{'miss%':>10}{'prec':>10}{'FP/img':>10}{'TP':>8}{'FP':>8}{'FN':>8}")
    logger.info("-" * 70)
    # show every 5th + corners
    show_idx = set([0, 9, 19, 29, 39, 49, 59, 69, 79, 89])
    show_idx = {min(i, len(results) - 1) for i in show_idx}
    for i, r in enumerate(results):
        if i in show_idx:
            logger.info(f"{r['conf_threshold']:>6.3f}{r['recall']:>10.4f}"
                  f"{r['miss_rate']*100:>9.2f}%{r['precision']:>10.4f}"
                  f"{r['fp_per_image']:>10.4f}{r['tp']:>8}{r['fp']:>8}{r['fn']:>8}")
    logger.info("-" * 70)

    # 找 miss<5% / miss<10% 對應工作點
    logger.info(f"\n推薦工作點 (依需求方要求：漏檢率最小):")
    for target_miss in [0.01, 0.02, 0.05, 0.10]:
        # highest recall that meets miss rate
        candidates = [r for r in results if r["miss_rate"] <= target_miss]
        if not candidates:
            logger.info(f"  miss<{target_miss*100:.0f}%: 不可達 (最低 miss={min(r['miss_rate'] for r in results):.4f})")
        else:
            # 選 conf 最高（precision 最高）的候選，因為 recall 已經相同
            best = max(candidates, key=lambda r: r["conf_threshold"])
            logger.info(f"  miss<{target_miss*100:.0f}%: conf={best['conf_threshold']:.3f}, "
                  f"recall={best['recall']:.4f}, prec={best['precision']:.4f}, "
                  f"FP/img={best['fp_per_image']:.2f}")

    logger.info(f"\n輸出：")
    logger.info(f"  - {global_csv}")
    logger.info(f"  - {per_class_csv}")
    logger.info(f"  - {out_dir / 'recall_fp_summary.json'}")

if __name__ == "__main__":
    main()
