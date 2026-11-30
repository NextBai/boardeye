"""Evaluate RF-DETR-Large PCB checkpoint on the DsPCBSD+ val split.

Usage:
    python eval_val.py --weights checkpoint_best_ema.pth

Output:
    eval_results.json — full pycocotools stats (mAP, AP50, AP75, per-class AP, AR)
    console summary table

Follows COCO evaluation conventions:
    AP @ IoU=0.50:0.95 | AP50 | AP75 | AP_small | AP_medium | AP_large
    AR_max=1 | AR_max=10 | AR_max=100 | AR_small | AR_medium | AR_large
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from collections import defaultdict
from pathlib import Path

import torch

# Re-use class config and inference helpers from infer.py
import infer as infer_mod

LOG = logging.getLogger("eval")


def run_predictions(model, val_image_dir: Path, gt: dict, conf: float, device: str, batch_size: int):
    """Run model on every val image. Returns COCO-results-format dict.

    `val_image_dir` should be the directory that *contains* the images/ subdir
    referenced by GT file_name fields. The function looks up each image by
    base-name (so a smoke run that prepended `images/` twice still works).
    """
    # Build (file_name, full_path, image_id) triples by basename to be robust
    # against GT paths that already include the images/ prefix or not.
    by_basename: dict[str, tuple[Path, int]] = {}
    for img in gt["images"]:
        rel = Path(img["file_name"])
        # Candidate: val_image_dir / rel, also try val_image_dir / rel.name
        candidates = [val_image_dir / rel, val_image_dir / rel.name, val_image_dir / "images" / rel.name]
        chosen = next((c for c in candidates if c.exists()), None)
        if chosen is not None:
            by_basename[rel.name] = (chosen, img["id"])

    image_paths = [p for p, _ in by_basename.values()]
    if not image_paths:
        LOG.error("No GT-referenced images found under %s", val_image_dir)
        return [], []
    LOG.info("Running inference on %d val images (batch_size=%d, conf=%.4f)", len(image_paths), batch_size, conf)

    t0 = time.time()
    detections, failed = infer_mod.run_inference(model, image_paths, conf, device, batch_size)
    elapsed = time.time() - t0
    total = sum(len(d["detections"]) for d in detections)
    LOG.info(
        "Inference done in %.1fs (%.3fs/img, %d detections, %d failed)",
        elapsed, elapsed / max(1, len(image_paths)), total, len(failed),
    )

    # Build COCO results: list of {image_id, category_id, bbox, score}
    name_to_image_id = {p.name: iid for p, iid in by_basename.values()}
    results = []
    for item in detections:
        img_id = name_to_image_id.get(item["image"])
        if img_id is None:
            continue
        for det in item["detections"]:
            x, y, w, h = det["bbox"]
            results.append({
                "image_id": img_id,
                "category_id": det["category_id"],
                "bbox": [x, y, w, h],
                "score": det["score"],
            })
    return results, failed


def build_gt_for_coco(gt_path: Path, val_image_dir: Path) -> dict:
    """Load and sanity-check the COCO GT file."""
    gt = json.loads(gt_path.read_text(encoding="utf-8"))
    # Validate that every referenced image exists
    n_missing = 0
    for img in gt["images"]:
        if not (val_image_dir / img["file_name"]).exists():
            n_missing += 1
    if n_missing:
        LOG.warning("%d GT-referenced images are missing on disk", n_missing)
    LOG.info(
        "GT: %d images, %d annotations, %d categories",
        len(gt["images"]), len(gt["annotations"]), len(gt["categories"]),
    )
    # Per-class support for the table
    counts: dict[int, int] = defaultdict(int)
    for ann in gt["annotations"]:
        counts[ann["category_id"]] += 1
    for cat in gt["categories"]:
        LOG.info("  class %d (%s): %d GT instances", cat["id"], cat["name"], counts.get(cat["id"], 0))
    return gt


def evaluate(gt: dict, results: list, cat_id_to_name: dict[int, str]):
    """Run pycocotools COCOeval. Returns a metrics dict."""
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval

    # Write a temp GT file (COCO needs the path, not the dict, for some versions)
    import tempfile
    with tempfile.NamedTemporaryFile("w", suffix=".json", encoding="utf-8", delete=False) as f:
        json.dump(gt, f)
        gt_path = f.name

    coco_gt = COCO(gt_path)

    # COCOeval expects results in COCO results format
    if not results:
        LOG.warning("No predictions to evaluate — AP will be 0")
        # Synthesize a no-op results list with the right shape (empty bbox list)
        results = [{"image_id": -1, "category_id": -1, "bbox": [0, 0, 1, 1], "score": 0.0}]
    coco_dt = coco_gt.loadRes(results)

    ev = COCOeval(coco_gt, coco_dt, iouType="bbox")
    ev.evaluate()
    ev.accumulate()
    ev.summarize()

    # Pull the standard 12 stats
    s = ev.stats  # numpy array of 12
    keys = [
        "AP",          # 0  mAP @ IoU=0.50:0.95
        "AP50",        # 1  mAP @ IoU=0.50
        "AP75",        # 2  mAP @ IoU=0.75
        "AP_small",    # 3
        "AP_medium",   # 4
        "AP_large",    # 5
        "AR_max1",     # 6
        "AR_max10",    # 7
        "AR_max100",   # 8
        "AR_small",    # 9
        "AR_medium",   # 10
        "AR_large",    # 11
    ]
    metrics = {k: float(s[i]) for i, k in enumerate(keys)}

    # Per-class AP via precision array (shape: [T, R, K, A, M])
    # T=IoU thresholds, R=recall thresholds, K=num_classes, A=area ranges, M=maxDets
    p = ev.eval["precision"]
    # Pre-count GT support per category (more reliable than peeking at eval internals)
    support_by_cat: dict[int, int] = defaultdict(int)
    for ann in gt["annotations"]:
        support_by_cat[ann["category_id"]] += 1
    per_class = {}
    # K dimension is the class index in the eval's category list (not raw id)
    cat_ids = [c["id"] for c in gt["categories"]]
    for k_idx, cat_id in enumerate(cat_ids):
        # AP @ 0.5:0.95 (all IoU, all area, maxDets=100)
        arr = p[:, :, k_idx, 0, 2]  # area_range idx 0 = "all", maxDets idx 2 = 100
        valid = arr[arr > -1]
        ap = float(valid.mean()) if valid.size else 0.0
        # AP@0.5 (IoU idx 0, all area, maxDets=100)
        arr50 = p[0, :, k_idx, 0, 2]
        valid50 = arr50[arr50 > -1]
        ap50 = float(valid50.mean()) if valid50.size else 0.0
        per_class[str(cat_id)] = {
            "name": cat_id_to_name.get(cat_id, str(cat_id)),
            "AP": ap,
            "AP50": ap50,
            "n_gt_support": support_by_cat.get(cat_id, 0),
        }
    metrics["per_class"] = per_class
    return metrics


def print_table(metrics: dict):
    pc = metrics["per_class"]
    print()
    print("=" * 72)
    print("Per-class AP on DsPCBSD+ val (mAP computed by pycocotools)")
    print("=" * 72)
    print(f"{'ID':>4} {'Name':<6} {'AP@[.5:.95]':>12} {'AP@.5':>10}")
    print("-" * 72)
    rows = sorted(pc.items(), key=lambda kv: int(kv[0]))
    for cid, v in rows:
        print(f"{cid:>4} {v['name']:<6} {v['AP']*100:>11.2f}% {v['AP50']*100:>9.2f}%")
    print("-" * 72)
    print(f"{'ALL':>4} {'mAP':<6} {metrics['AP']*100:>11.2f}% {metrics['AP50']*100:>9.2f}%")
    print("=" * 72)
    print(f"AP@.75        : {metrics['AP75']*100:.2f}%")
    print(f"AP_small/med/lg: {metrics['AP_small']*100:.2f}% / {metrics['AP_medium']*100:.2f}% / {metrics['AP_large']*100:.2f}%")
    print(f"AR@1/10/100   : {metrics['AR_max1']*100:.2f}% / {metrics['AR_max10']*100:.2f}% / {metrics['AR_max100']*100:.2f}%")
    print()


def main():
    parser = argparse.ArgumentParser(description="Evaluate RF-DETR-Large on DsPCBSD+ val set")
    parser.add_argument("--weights", required=True, help="Path to .pth checkpoint")
    parser.add_argument(
        "--val-dir",
        default=str(Path(__file__).resolve().parents[2] / "DsPCBSD+_coco_rfdetr" / "valid"),
        help="DsPCBSD+ val directory (must contain _annotations.coco.json + images/)",
    )
    parser.add_argument("--conf", type=float, default=0.001, help="Confidence threshold (use 0.001 to let COCO AP do the filtering)")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--dtype", choices=("fp32", "fp16"), default="fp16")
    parser.add_argument("--output", default="eval_results.json")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="[%(asctime)s] %(levelname)s %(name)s: %(message)s", datefmt="%H:%M:%S")

    val_dir = Path(args.val_dir)
    gt_path = val_dir / "_annotations.coco.json"
    img_dir = val_dir / "images"
    if not gt_path.exists():
        LOG.error("GT annotations not found at %s", gt_path)
        sys.exit(1)
    if not img_dir.exists():
        LOG.error("Image dir not found at %s", img_dir)
        sys.exit(1)

    gt = build_gt_for_coco(gt_path, img_dir)
    cat_id_to_name = {c["id"]: c["name"] for c in gt["categories"]}

    model = infer_mod.load_model(args.weights, args.device, dtype=args.dtype, batch_size=args.batch_size)
    results, failed = run_predictions(model, img_dir, gt, args.conf, args.device, args.batch_size)
    if failed:
        LOG.warning("%d images failed during inference (recorded in eval_results.json)", len(failed))

    metrics = evaluate(gt, results, cat_id_to_name)
    print_table(metrics)

    out = {
        "checkpoint": str(Path(args.weights).resolve()),
        "val_dir": str(val_dir.resolve()),
        "num_val_images": len(gt["images"]),
        "num_val_annotations": len(gt["annotations"]),
        "num_predictions": len(results),
        "failed_images": [{"name": n, "error": e} for n, e in failed],
        "config": {
            "conf": args.conf,
            "device": args.device,
            "batch_size": args.batch_size,
            "dtype": args.dtype,
        },
        "metrics": metrics,
    }
    Path(args.output).write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    LOG.info("Wrote %s", args.output)


if __name__ == "__main__":
    main()
