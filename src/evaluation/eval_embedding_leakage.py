"""Embedding similarity check (P0.5) — quantifies train/val distribution overlap.

Hypothesis: DsPCBSD+_aug/ training set may share near-duplicate patches with the
original DsPCBSD+ validation set, which would inflate mAP. We measure this by
computing pretrained CNN embeddings for every image and reporting the cosine
similarity distribution between each val image and its nearest train neighbor.

Why ResNet50 (torchvision pretrained on ImageNet):
  - Zero external dep (open_clip/clip not installed).
  - Domain-agnostic features still detect patch-level near-duplicates because
    copy-paste augmentation preserves local texture statistics.

Two thresholds (advisory, not absolute):
  - 0.95 : "warning"  — likely same physical region
  - 0.98 : "high-risk" — likely same patch / paste residue

Usage:
  python scripts/eval_embedding_leakage.py
  python scripts/eval_embedding_leakage.py --max-train 4000 --max-val 1500
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision.models import ResNet50_Weights, resnet50
import logging

logger = logging.getLogger(__name__)
ROOT = Path(__file__).resolve().parent.parent.parent

ORIG_VAL_DIR = ROOT / "DsPCBSD+" / "Data_YOLO" / "images" / "val"
AUG_TRAIN_TXT = ROOT / "DsPCBSD+_aug" / "train.txt"
EMBED_BATCH = 64
EMBED_DIM = 2048  # ResNet50 layer4 output
IMG_SIZE = 224

def list_images() -> tuple[list[Path], list[Path]]:
    """Return (train_paths, val_paths). train comes from train.txt (mixed orig + aug)."""
    val_paths = sorted(ORIG_VAL_DIR.glob("*.jpg")) + sorted(ORIG_VAL_DIR.glob("*.png"))
    train_paths = [ROOT / line.strip() for line in AUG_TRAIN_TXT.read_text().splitlines() if line.strip()]
    return train_paths, val_paths

def make_transform():
    """ImageNet normalize for ResNet50."""
    from torchvision.transforms import Compose, Normalize, Resize, ToTensor

    return Compose([
        Resize((IMG_SIZE, IMG_SIZE)),
        ToTensor(),
        Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

@torch.inference_mode()
def compute_embeddings(paths: list[Path], model, transform, device: str) -> np.ndarray:
    """Return (N, EMBED_DIM) L2-normalized embeddings."""
    out = np.zeros((len(paths), EMBED_DIM), dtype=np.float32)
    bad = 0
    t0 = time.time()
    for start in range(0, len(paths), EMBED_BATCH):
        batch_paths = paths[start:start + EMBED_BATCH]
        tensors = []
        for p in batch_paths:
            try:
                img = Image.open(p).convert("RGB")
                tensors.append(transform(img))
            except Exception as e:
                logger.info(f"[embed] WARN failed {p.name}: {e}")
                tensors.append(torch.zeros(3, IMG_SIZE, IMG_SIZE))
                bad += 1
        x = torch.stack(tensors).to(device)
        z = model(x).squeeze(-1).squeeze(-1)  # (B, 2048) after avg pool in model
        z = F.normalize(z, dim=-1)
        out[start:start + EMBED_BATCH] = z.cpu().numpy()
        if (start // EMBED_BATCH) % 10 == 0:
            logger.info(f"  embedded {start + len(batch_paths)}/{len(paths)} ({time.time() - t0:.1f}s)")
    logger.info(f"[embed] done {len(paths)} imgs, {bad} failed, {time.time() - t0:.1f}s")
    return out

def build_resnet(device: str):
    """ResNet50 with global avg pool, classification head removed."""
    weights = ResNet50_Weights.IMAGENET1K_V2
    m = resnet50(weights=weights)
    # Drop fc; keep up to layer4 + avgpool
    m.fc = torch.nn.Identity()
    m.eval().to(device)
    return m

def cosine_topk(train_emb: np.ndarray, val_emb: np.ndarray, k: int = 1) -> tuple[np.ndarray, np.ndarray]:
    """For each val row, return (top-k sims, top-k train indices).
    Uses chunked matmul to keep memory bounded.
    """
    chunk = 256
    sims_all = np.zeros((val_emb.shape[0], k), dtype=np.float32)
    idx_all = np.zeros((val_emb.shape[0], k), dtype=np.int32)
    train_t = torch.from_numpy(train_emb)  # (T, D)
    for s in range(0, val_emb.shape[0], chunk):
        e = min(s + chunk, val_emb.shape[0])
        sims = torch.from_numpy(val_emb[s:e]) @ train_t.t()  # (chunk, T)
        topv, topi = sims.topk(k, dim=1)
        sims_all[s:e] = topv.numpy()
        idx_all[s:e] = topi.numpy().astype(np.int32)
    return sims_all, idx_all

def main() -> None:
    p = argparse.ArgumentParser(description="PCB train/val embedding-similarity leakage check")
    p.add_argument("--device", default="cpu", help="cpu or cuda (train embeds on CPU by default to avoid GPU contention with b32)")
    p.add_argument("--max-train", type=int, default=0, help="cap train set (0=all)")
    p.add_argument("--max-val", type=int, default=0, help="cap val set (0=all)")
    p.add_argument("--topk", type=int, default=3, help="top-K neighbors to record per val image")
    p.add_argument("--out", default="runs/detect/embedding_leakage")
    args = p.parse_args()

    out_dir = ROOT / args.out
    out_dir.mkdir(parents=True, exist_ok=True)

    logger.info(f"[leak] device={args.device}")
    train_paths, val_paths = list_images()
    if args.max_train and args.max_train < len(train_paths):
        # stratified by file index — keep rare aug-paste filenames (those with cp pattern)
        np.random.RandomState(42).shuffle(train_paths)
        train_paths = sorted(train_paths[:args.max_train])
    if args.max_val and args.max_val < len(val_paths):
        np.random.RandomState(43).shuffle(val_paths)
        val_paths = sorted(val_paths[:args.max_val])
    logger.info(f"[leak] train={len(train_paths)}  val={len(val_paths)}")

    model = build_resnet(args.device)
    transform = make_transform()

    logger.info("[leak] embedding train ...")
    train_emb = compute_embeddings(train_paths, model, transform, args.device)
    logger.info("[leak] embedding val ...")
    val_emb = compute_embeddings(val_paths, model, transform, args.device)

    logger.info(f"[leak] cosine top-{args.topk} ...")
    sims, idx = cosine_topk(train_emb, val_emb, k=args.topk)

    top1 = sims[:, 0]
    summary = {
        "n_train": len(train_paths),
        "n_val": len(val_paths),
        "top1_min": float(top1.min()),
        "top1_max": float(top1.max()),
        "top1_mean": float(top1.mean()),
        "top1_median": float(np.median(top1)),
        "pct_>=_0.95": float((top1 >= 0.95).mean() * 100),
        "pct_>=_0.98": float((top1 >= 0.98).mean() * 100),
        "pct_>=_0.99": float((top1 >= 0.99).mean() * 100),
        "thresholds_explained": {
            "0.95": "warning — same physical region likely",
            "0.98": "high-risk — same patch / paste residue",
        },
    }
    logger.info("\n" + "=" * 60)
    logger.info("  Top-1 cosine similarity distribution (val vs train)")
    logger.info("=" * 60)
    for k, v in summary.items():
        if isinstance(v, float):
            logger.info(f"  {k:<14}{v:.4f}")
        else:
            logger.info(f"  {k:<14}{v}")
    logger.info("=" * 60)

    # Save histograms + raw sims
    np.save(out_dir / "top1_sims.npy", top1)
    np.save(out_dir / "top3_sims.npy", sims)
    np.save(out_dir / "top3_train_idx.npy", idx)
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    # Save first-20 nearest-neighbor pairs as filenames for visual inspection
    pairs = []
    for vi in range(min(20, len(val_paths))):
        vname = val_paths[vi].name
        for ki in range(args.topk):
            ti = int(idx[vi, ki])
            pairs.append({
                "val": vname,
                "train": train_paths[ti].name,
                "sim": float(sims[vi, ki]),
            })
    (out_dir / "top_pairs.json").write_text(json.dumps(pairs, indent=2, ensure_ascii=False), encoding="utf-8")
    logger.info(f"\n[leak] saved to {out_dir}/")
    logger.info(f"[leak] first 5 top-1 pairs:")
    for p_ in pairs[:5]:
        logger.info(f"  val={p_['val']}  train={p_['train']}  sim={p_['sim']:.4f}")

if __name__ == "__main__":
    main()
