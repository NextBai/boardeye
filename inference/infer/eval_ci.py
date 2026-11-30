"""Multi-seed evaluation on DsPCBSD+ val set.

Runs eval_val.py's pipeline under different torch + numpy seeds, then computes
mean / std / 95% CI for the headline COCO metrics and per-class AP.

The seeds do NOT change the trained checkpoint — they only affect:
  * cuDNN algorithm selection (torch.backends.cudnn.benchmark)
  * any non-deterministic ops in postprocessing
This is a *latent variability* measurement: even with a fixed checkpoint,
repeated eval runs will produce slightly different numbers due to GPU
non-determinism. Reporting CI makes the headline mAP honest.

Usage:
    python eval_ci.py --weights checkpoint_best_ema.pth --seeds 0 1 2 \\
                      --batch-size 16 --output eval_results_ci.json

The CI for k seeds uses Student's t distribution: mean ± t_{k-1, 0.975} * std / sqrt(k)
For k=3, t = 4.303, so CI is wide — that's the honest signal of low-seed noise.
"""
from __future__ import annotations

import argparse
import json
import logging
import random
import statistics
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

# Reuse the eval pipeline
import eval_val

LOG = logging.getLogger("eval_ci")


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    # cudnn.deterministic is the big one — flips autotuner off
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def t_critical_95(df: int) -> float:
    """Two-sided 95% Student's t critical value. Hardcoded small-k table — we
    never run more than 5 seeds in practice."""
    table = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571}
    return table.get(df, 2.571)


def run_one_seed(seed: int, args, val_dir: Path) -> dict:
    """Run one full eval under a given seed. Returns metrics dict."""
    LOG.info("=" * 60)
    LOG.info("SEED %d — starting", seed)
    LOG.info("=" * 60)
    set_seed(seed)

    gt_path = val_dir / "_annotations.coco.json"
    img_dir = val_dir / "images"
    gt = eval_val.build_gt_for_coco(gt_path, img_dir)
    cat_id_to_name = {c["id"]: c["name"] for c in gt["categories"]}

    model = eval_val.infer_mod.load_model(
        args.weights, args.device, dtype=args.dtype, batch_size=args.batch_size,
    )
    t0 = time.time()
    results, failed = eval_val.run_predictions(
        model, img_dir, gt, args.conf, args.device, args.batch_size,
    )
    inference_seconds = time.time() - t0

    # We don't need the full COCOeval summary table each time — only metrics
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval
    import tempfile

    with tempfile.NamedTemporaryFile("w", suffix=".json", encoding="utf-8", delete=False) as f:
        json.dump(gt, f)
        gt_path_tmp = f.name
    coco_gt = COCO(gt_path_tmp)
    coco_dt = coco_gt.loadRes(results) if results else coco_gt.loadRes([{"image_id": -1, "category_id": -1, "bbox": [0, 0, 1, 1], "score": 0.0}])
    ev = COCOeval(coco_gt, coco_dt, iouType="bbox")
    ev.evaluate()
    ev.accumulate()
    # summarize() populates ev.stats (the 12-element aggregate array) and
    # also ev.eval['precision'] (used below for per-class AP). It prints
    # a verbose table — we suppress stdout for the per-seed runs and
    # print the multi-seed summary once at the end instead.
    import contextlib, io
    with contextlib.redirect_stdout(io.StringIO()):
        ev.summarize()

    s = ev.stats
    keys = ["AP", "AP50", "AP75", "AP_small", "AP_medium", "AP_large",
            "AR_max1", "AR_max10", "AR_max100", "AR_small", "AR_medium", "AR_large"]
    metrics = {k: float(s[i]) for i, k in enumerate(keys)}

    # Per-class AP
    p = ev.eval["precision"]
    support_by_cat: dict[int, int] = defaultdict(int)
    for ann in gt["annotations"]:
        support_by_cat[ann["category_id"]] += 1
    per_class = {}
    cat_ids = [c["id"] for c in gt["categories"]]
    for k_idx, cat_id in enumerate(cat_ids):
        arr = p[:, :, k_idx, 0, 2]
        valid = arr[arr > -1]
        ap = float(valid.mean()) if valid.size else 0.0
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
    metrics["inference_seconds"] = inference_seconds
    metrics["seed"] = seed

    LOG.info(
        "SEED %d: mAP@0.5:0.95=%.4f  mAP@0.5=%.4f  (%.1fs, %d failed)",
        seed, metrics["AP"], metrics["AP50"], inference_seconds, len(failed),
    )
    return metrics


def aggregate(seed_results: list[dict]) -> dict:
    """Compute mean / std / 95% CI across seeds for top-level metrics and per-class AP."""
    k = len(seed_results)
    df = k - 1
    t_crit = t_critical_95(df) if df >= 1 else float("nan")

    top_keys = ["AP", "AP50", "AP75", "AP_small", "AP_medium", "AP_large",
                "AR_max1", "AR_max10", "AR_max100", "inference_seconds"]

    summary: dict = {"n_seeds": k, "df": df, "t_critical_95": t_crit, "metrics": {}}
    for kk in top_keys:
        vals = [r[kk] for r in seed_results]
        mean = statistics.fmean(vals)
        std = statistics.pstdev(vals) if k > 1 else 0.0
        # 95% CI = mean ± t * std / sqrt(k)
        sem = std / (k ** 0.5) if k > 1 else 0.0
        ci95 = t_crit * sem if df >= 1 else 0.0
        summary["metrics"][kk] = {
            "mean": mean,
            "std": std,
            "sem": sem,
            "ci95": ci95,
            "ci95_low": mean - ci95,
            "ci95_high": mean + ci95,
            "values": vals,
        }

    # Per-class: aggregate per category_id
    class_keys = set()
    for r in seed_results:
        class_keys.update(r["per_class"].keys())
    per_class_agg = {}
    for cid in sorted(class_keys, key=int):
        name = seed_results[0]["per_class"][cid]["name"]
        n_gt = seed_results[0]["per_class"][cid]["n_gt_support"]
        for kind in ("AP", "AP50"):
            vals = [r["per_class"][cid][kind] for r in seed_results]
            mean = statistics.fmean(vals)
            std = statistics.pstdev(vals) if k > 1 else 0.0
            sem = std / (k ** 0.5) if k > 1 else 0.0
            ci95 = t_crit * sem if df >= 1 else 0.0
            per_class_agg.setdefault(cid, {"name": name, "n_gt_support": n_gt})[kind] = {
                "mean": mean,
                "std": std,
                "ci95_low": mean - ci95,
                "ci95_high": mean + ci95,
            }
    summary["per_class"] = per_class_agg
    return summary


def print_table(summary: dict):
    m = summary["metrics"]
    k = summary["n_seeds"]
    print()
    print("=" * 72)
    print(f"Multi-seed summary — {k} seeds, 95% CI via Student's t(df={summary['df']})")
    print("=" * 72)
    print(f"{'Metric':<22} {'Mean':>8} {'Std':>8} {'95% CI':>16}")
    print("-" * 72)
    for kk in ["AP", "AP50", "AP75", "AP_small", "AP_medium", "AP_large",
               "AR_max1", "AR_max10", "AR_max100", "inference_seconds"]:
        if kk == "inference_seconds":
            print(f"{kk:<22} {m[kk]['mean']:>7.2f}s {m[kk]['std']:>7.2f}s ±{m[kk]['ci95']:>6.2f}s")
        else:
            print(f"{kk:<22} {m[kk]['mean']*100:>7.2f}% {m[kk]['std']*100:>7.2f}% ±{m[kk]['ci95']*100:>6.2f}%  [{m[kk]['ci95_low']*100:.2f}–{m[kk]['ci95_high']*100:.2f}]")
    print("=" * 72)
    print()
    print("Per-class AP@[.5:.95] — mean ± 95% CI")
    print(f"{'ID':>3} {'Name':<6} {'AP':>10} {'95% CI':>18}  {'GT':>5}")
    for cid, v in summary["per_class"].items():
        ap = v["AP"]
        print(f"{cid:>3} {v['name']:<6} {ap['mean']*100:>9.2f}% [{ap['ci95_low']*100:.2f}–{ap['ci95_high']*100:.2f}]  {v['n_gt_support']:>5}")
    print()


def main():
    parser = argparse.ArgumentParser(description="Multi-seed CI evaluation on DsPCBSD+ val")
    parser.add_argument("--weights", required=True)
    parser.add_argument("--val-dir", default=str(Path(__file__).resolve().parents[2] / "DsPCBSD+_coco_rfdetr" / "valid"))
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--conf", type=float, default=0.001)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--dtype", choices=("fp32", "fp16"), default="fp16")
    parser.add_argument("--output", default="eval_results_ci.json")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="[%(asctime)s] %(levelname)s %(name)s: %(message)s", datefmt="%H:%M:%S")

    val_dir = Path(args.val_dir)
    if not (val_dir / "_annotations.coco.json").exists():
        LOG.error("GT not found at %s", val_dir / "_annotations.coco.json")
        sys.exit(1)

    seed_results = []
    t_overall = time.time()
    for s in args.seeds:
        seed_results.append(run_one_seed(s, args, val_dir))
    overall = time.time() - t_overall
    LOG.info("All %d seeds done in %.1fs", len(args.seeds), overall)

    summary = aggregate(seed_results)
    print_table(summary)

    out = {
        "checkpoint": str(Path(args.weights).resolve()),
        "val_dir": str(val_dir.resolve()),
        "n_seeds": len(args.seeds),
        "seeds": args.seeds,
        "config": {
            "conf": args.conf,
            "device": args.device,
            "batch_size": args.batch_size,
            "dtype": args.dtype,
            "cudnn_deterministic": True,
        },
        "summary": summary,
        "per_seed": seed_results,
    }
    Path(args.output).write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    LOG.info("Wrote %s", args.output)


if __name__ == "__main__":
    main()
