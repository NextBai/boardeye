"""5-fold cross-validation split for PCB YOLO dataset (2026-07-29).

Generates k stratified-ish fold splits (no per-class stratification — defect
co-occurrence is multi-label, so plain random k-fold is fine for ensemble).
Output: k yaml files under DsPCBSD+_aug/ that point train -> kth subset and
val -> remainder. The original train.txt / data.yaml stay untouched.

Usage:
  python scripts/make_kfold.py --k 5 --seed 42
  # produces:
  #   DsPCBSD+_aug/fold_0.yaml  (train = 80% subset 0, val = 20% subset 0)
  #   DsPCBSD+_aug/fold_1.yaml  ...
  #   ...
  #   DsPCBSD+_aug/folds_manifest.json

Then train each fold:
  python scripts/train.py --data DsPCBSD+_aug/fold_0.yaml --name yolo26x_fold0 --epochs 100
  python scripts/train.py --data DsPCBSD+_aug/fold_1.yaml --name yolo26x_fold1 --epochs 100
  ...
"""

import argparse
import json
import random
import shutil
import sys
from pathlib import Path

import yaml
import logging

logger = logging.getLogger(__name__)
ROOT = Path(__file__).resolve().parent.parent.parent

def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--k", type=int, default=5)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--src-yaml", default=str(ROOT / "DsPCBSD+_aug" / "data.yaml"))
    args = p.parse_args()

    src = Path(args.src_yaml)
    with open(src, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    # Use the resolved-yaml approach (absolute paths) so ultralytics finds files.
    src_resolved = ROOT / "DsPCBSD+_aug" / ".resolved.yaml"
    with open(src_resolved, encoding="utf-8") as f:
        cfg_abs = yaml.safe_load(f)

    train_txt = ROOT / "DsPCBSD+_aug" / "train.txt"
    lines = [ln.strip() for ln in train_txt.read_text(encoding="utf-8", errors="replace").splitlines() if ln.strip()]
    n = len(lines)
    logger.info(f"[kfold] source train.txt has {n} entries")

    rng = random.Random(args.seed)
    indices = list(range(n))
    rng.shuffle(indices)
    folds = [indices[i::args.k] for i in range(args.k)]  # round-robin assign
    # ^ Each fold is ~ n/k; some folds may have 1 extra (for non-divisible n).
    sizes = [len(f) for f in folds]
    logger.info(f"[kfold] k={args.k}  per-fold sizes={sizes}  sum={sum(sizes)}")

    out_manifest = ROOT / "DsPCBSD+_aug" / "folds_manifest.json"
    manifest = {"k": args.k, "seed": args.seed, "n_total": n, "folds": []}
    for fi in range(args.k):
        fold_train_idx = [j for j in indices if j not in folds[fi]]
        fold_val_idx = folds[fi]
        fold_train_lines = [lines[j] for j in fold_train_idx]
        fold_val_lines = [lines[j] for j in fold_val_idx]
        # Write txt files
        tr_txt = ROOT / "DsPCBSD+_aug" / f"train_fold{fi}.txt"
        va_txt = ROOT / "DsPCBSD+_aug" / f"val_fold{fi}.txt"
        tr_txt.write_text("\n".join(fold_train_lines) + "\n", encoding="utf-8")
        va_txt.write_text("\n".join(fold_val_lines) + "\n", encoding="utf-8")
        # Write yaml (absolute-pathed) for ultralytics
        cfg_k = dict(cfg_abs)
        cfg_k["train"] = f"DsPCBSD+_aug/train_fold{fi}.txt"
        cfg_k["val"] = f"DsPCBSD+_aug/val_fold{fi}.txt"
        out_yaml = ROOT / "DsPCBSD+_aug" / f"fold_{fi}.yaml"
        out_yaml.write_text(yaml.safe_dump(cfg_k, sort_keys=False, allow_unicode=True), encoding="utf-8")
        manifest["folds"].append({
            "fold": fi,
            "yaml": str(out_yaml.relative_to(ROOT)),
            "n_train": len(fold_train_lines),
            "n_val": len(fold_val_lines),
        })
        logger.info(f"[kfold] fold{fi}: train={len(fold_train_lines)} val={len(fold_val_lines)} -> {out_yaml.name}")
    out_manifest.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    logger.info(f"[kfold] manifest -> {out_manifest.relative_to(ROOT)}")

if __name__ == "__main__":
    main()
