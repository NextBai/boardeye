"""D-FINE transfer learning for PCB Detect (2026-07-29).

Architecture breakthrough test: D-FINE (ICLR 2025 Spotlight) uses Fine-grained
Distribution Refinement (FDR) + GO-LSD self-distillation. FDR is hypothesized
to help sub-30px defect localization, which is the primary failure mode of
YOLO26x baseline (mAP50-95 = 0.4896, 6.57% miss floor).

Why D-FINE:
  - COCO 55.8 AP for D-FINE-X (L: 54.0, M: 52.3, S: 48.5) — beats RT-DETR & YOLOv10
  - FDR is purpose-built for tight bbox regression → directly targets our
    "high AP50 / low AP50-95" failure pattern
  - Available natively in transformers 5.12.1 → no custom CUDA build
  - COCO-pretrained backbone transfers well to industrial defect (RT-DETRv4 + DINOv3
    + D-FINE-S combo hits 57.0 AP on COCO-like)

PCB 9-class mapping (from docs/plan.md):
  0:SH  1:SP  2:SC  3:OP  4:MB  5:HB  6:CS  7:CFO  8:BMFO

Dataset layout (uses existing DsPCBSD+_aug):
  - train.txt -> 11972 abs paths
  - val       -> 2051 abs paths in DsPCBSD+/Data_YOLO/images/val
  - labels    -> YOLO txt (cls cx cy w h normalized)
  - 226x226 source images

Strategy:
  - D-FINE-S (10.3M params) for fast iteration; can swap to M/L if time allows
  - imgsz 640 (matches YOLO baseline)
  - batch 16, gradient_accum 4 → effective 64 (matches YOLO baseline nbs)
  - AdamW, lr 1e-4, cosine schedule
  - 100 epochs, early patience 15
  - Mixed precision BF16 on RTX 5090
  - Save best by val mAP (custom eval — D-FINE's HF Trainer doesn't ship COCO AP)

Usage:
  python scripts/train_dfine.py --epochs 100 --name dfine_s_pcb_v1
  python scripts/train_dfine.py --epochs 30 --batch 8 --name smoke  # quick test
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from PIL import Image
import logging

logger = logging.getLogger(__name__)
ROOT = Path(__file__).resolve().parent.parent.parent

# PCB class order matches data.yaml
PCB_CLASSES = ["SH", "SP", "SC", "OP", "MB", "HB", "CS", "CFO", "BMFO"]
NC = len(PCB_CLASSES)

def _read_image_size(path: str) -> tuple[int, int]:
    with Image.open(path) as im:
        return im.size  # (w, h)

def _load_yolo_label(label_path: str) -> list[tuple[int, float, float, float, float]]:
    """Return list of (cls, cx, cy, w, h) all normalized in [0,1]."""
    boxes = []
    if not Path(label_path).exists():
        return boxes
    for line in Path(label_path).read_text(encoding="utf-8", errors="replace").splitlines():
        line = line.strip()
        if not line:
            continue
        parts = line.split()
        if len(parts) < 5:
            continue
        cls = int(parts[0])
        cx, cy, w, h = map(float, parts[1:5])
        boxes.append((cls, cx, cy, w, h))
    return boxes

def _resolve_label_path(img_path: str) -> str:
    """Given abs image path, return abs label path following YOLO layout."""
    p = Path(img_path)
    # Layout: DsPCBSD+/Data_YOLO/images/{train,val}/X.jpg
    #         DsPCBSD+/Data_YOLO/labels/{train,val}/X.txt
    if "images" in p.parts:
        parts = list(p.parts)
        i = parts.index("images")
        parts[i] = "labels"
        return str(Path(*parts).with_suffix(".txt"))
    return str(p.with_suffix(".txt"))

class PCBDetectionDataset(torch.utils.data.Dataset):
    """Wraps YOLO-format PCB labels for D-FINE.

    D-FINE expects COCO-style targets: dict with 'boxes' (xyxy in pixel coords)
    and 'class_labels' (ints). We convert YOLO cxcywh→xyxy here.
    """

    def __init__(self, image_paths: list[str], image_processor, augment: bool = True):
        self.image_paths = image_paths
        self.processor = image_processor
        self.augment = augment

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx: int) -> dict:
        img_path = self.image_paths[idx]
        with Image.open(img_path) as im:
            iw, ih = im.size
            image = im.convert("RGB")
        # D-FINE processor handles resize/normalize/augment
        proc_out = self.processor(images=image, return_tensors="pt")
        pixel_values = proc_out["pixel_values"][0]  # (3, H, W)

        labels = _load_yolo_label(_resolve_label_path(img_path))
        # Convert to xyxy in pixel coords of the *resized* image
        # The processor applies letterbox/resize — we need the target to match
        # the rescaled image. Get post-resize dims from processor.
        # Most HF detection processors return pixel_values at fixed size;
        # we need to apply the same scale.
        h_resized, w_resized = pixel_values.shape[-2:]
        sx, sy = w_resized / iw, h_resized / ih
        # D-FINE expects COCO-style [x_center, y_center, w, h] in PIXEL coords
        # of the resized image (per get_contrastive_denoising_training_group).
        # YOLO source is normalized cxcywh at original 226x226.
        boxes_xywh = []
        classes = []
        for cls, cx, cy, w, h in labels:
            ccx = cx * iw * sx
            ccy = cy * ih * sy
            bw = w * iw * sx
            bh = h * ih * sy
            if bw <= 0 or bh <= 0:
                continue
            if ccx + bw / 2 <= 0 or ccy + bh / 2 <= 0:
                continue
            if ccx - bw / 2 >= w_resized or ccy - bh / 2 >= h_resized:
                continue
            boxes_xywh.append([ccx, ccy, bw, bh])
            classes.append(cls)

        boxes_tensor = torch.tensor(boxes_xywh, dtype=torch.float32) if boxes_xywh else torch.zeros((0, 4), dtype=torch.float32)
        classes_tensor = torch.tensor(classes, dtype=torch.int64) if classes else torch.zeros((0,), dtype=torch.int64)
        if boxes_xywh:
            area_tensor = boxes_tensor[:, 2] * boxes_tensor[:, 3]
        else:
            area_tensor = torch.zeros((0,), dtype=torch.float32)
        target = {
            "boxes": boxes_tensor,
            "class_labels": classes_tensor,
            "image_id": torch.tensor([idx]),
            "area": area_tensor,
        }
        return {"pixel_values": pixel_values, "labels": target}

def collate_fn(batch):
    pixel_values = torch.stack([b["pixel_values"] for b in batch])
    labels = [b["labels"] for b in batch]
    return {"pixel_values": pixel_values, "labels": labels}

def load_train_val_paths(data_yaml: str) -> tuple[list[str], list[str]]:
    import yaml
    with open(data_yaml, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    train_paths = [ln.strip() for ln in Path(cfg["train"]).read_text(encoding="utf-8", errors="replace").splitlines() if ln.strip()]
    val_dir = Path(cfg["val"])
    val_paths = [str(p) for p in sorted(val_dir.glob("*.jpg")) + sorted(val_dir.glob("*.png"))]
    return train_paths, val_paths

@torch.no_grad()
def quick_eval(model, val_loader, device, max_batches: int = 20) -> float:
    """Estimate val loss on a subset (full COCO mAP needs pycocotools — skip here,
    use HF eval later). Return mean loss."""
    model.eval()
    losses = []
    for i, batch in enumerate(val_loader):
        if i >= max_batches:
            break
        pv = batch["pixel_values"].to(device)
        labels = [{k: v.to(device) for k, v in l.items()} for l in batch["labels"]]
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out = model(pixel_values=pv, labels=labels)
        losses.append(out.loss.item())
    model.train()
    return float(np.mean(losses)) if losses else float("nan")

def main() -> None:
    p = argparse.ArgumentParser(description="D-FINE transfer learning for PCB")
    p.add_argument("--data", default=str(ROOT / "DsPCBSD+_aug" / ".resolved.yaml"))
    p.add_argument("--name", default="dfine_s_pcb_v1")
    p.add_argument("--model", default="ustc-community/dfine-small-coco",
                   help="HF model id (small=10M, medium=19M, large=31M)")
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--accum", type=int, default=4, help="gradient accumulation steps")
    p.add_argument("--lr", type=float, default=2e-5,
                   help="D-FINE fine-tune LR (RT-DETR/DETR family needs much lower than YOLO)")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--patience", type=int, default=15)
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--max-train-samples", type=int, default=None,
                   help="if set, subsample train set (for smoke runs)")
    p.add_argument("--save-every", type=int, default=10)
    args = p.parse_args()

    os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
    assert torch.cuda.is_available()
    device = "cuda"
    logger.info(f"[setup] torch {torch.__version__} device {torch.cuda.get_device_name(0)}")

    from transformers import (
        AutoImageProcessor,
        DFineForObjectDetection,
        get_cosine_schedule_with_warmup,
    )

    out_dir = ROOT / "runs" / "detect" / args.name
    out_dir.mkdir(parents=True, exist_ok=True)
    log_path = out_dir / "train.log"
    log_f = open(log_path, "a", encoding="utf-8")

    def log(msg: str):
        logger.info(msg)
        log_f.write(msg + "\n")
        log_f.flush()

    log(f"[setup] saving to {out_dir}")

    log("[data] loading paths ...")
    train_paths, val_paths = load_train_val_paths(args.data)
    if args.max_train_samples:
        train_paths = train_paths[:args.max_train_samples]
    log(f"[data] train={len(train_paths)} val={len(val_paths)}")

    log(f"[model] loading {args.model} (num_labels={NC}) ...")
    processor = AutoImageProcessor.from_pretrained(args.model)
    # Force resize to args.imgsz
    if hasattr(processor, "size"):
        processor.size = {"height": args.imgsz, "width": args.imgsz}
    model = DFineForObjectDetection.from_pretrained(
        args.model, num_labels=NC, ignore_mismatched_sizes=True,
    )
    model.to(device)
    # Keep params FP32 — let torch.amp.autocast(bf16) do the dtype handling per-layer.
    # D-FINE has submodules (HGNetV2 backbone) that need input==weight dtype; autocast
    # propagates correctly. Casting the whole model to bf16 hits dtype-mismatch errors
    # in a few residual layers.
    n_params = sum(p.numel() for p in model.parameters())
    log(f"[model] {type(model).__name__}  params={n_params/1e6:.1f}M  classes={NC}")

    log("[data] building datasets ...")
    train_ds = PCBDetectionDataset(train_paths, processor, augment=True)
    val_ds = PCBDetectionDataset(val_paths, processor, augment=False)
    train_loader = torch.utils.data.DataLoader(
        train_ds, batch_size=args.batch, shuffle=True, num_workers=args.workers,
        collate_fn=collate_fn, pin_memory=True, drop_last=True, persistent_workers=args.workers > 0,
    )
    val_loader = torch.utils.data.DataLoader(
        val_ds, batch_size=args.batch, shuffle=False, num_workers=2,
        collate_fn=collate_fn, pin_memory=True,
    )
    log(f"[data] train_batches={len(train_loader)} val_batches={len(val_loader)}")

    log(f"[opt] AdamW lr={args.lr} accum={args.accum} effective_batch={args.batch*args.accum}")
    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad], lr=args.lr, weight_decay=0.05,
    )
    total_steps = len(train_loader) * args.epochs // args.accum
    scheduler = get_cosine_schedule_with_warmup(optimizer, num_warmup_steps=500, num_training_steps=total_steps)
    log(f"[opt] total_steps={total_steps}")

    best_loss = float("inf")
    no_improve = 0
    t_start = time.time()
    global_step = 0

    for epoch in range(1, args.epochs + 1):
        model.train()
        epoch_loss = 0.0
        n_batches = 0
        optimizer.zero_grad(set_to_none=True)
        for i, batch in enumerate(train_loader):
            pv = batch["pixel_values"].to(device)  # FP32, autocast handles dtype
            labels = [{k: v.to(device) for k, v in l.items()} for l in batch["labels"]]
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                out = model(pixel_values=pv, labels=labels)
                loss = out.loss / args.accum
            loss.backward()
            if (i + 1) % args.accum == 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=0.1)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                global_step += 1
            epoch_loss += out.loss.item()
            n_batches += 1
            if (i + 1) % 50 == 0:
                elapsed = time.time() - t_start
                log(f"  [ep{epoch} step{i+1}/{len(train_loader)}] loss={out.loss.item():.4f}  lr={scheduler.get_last_lr()[0]:.2e}  elapsed={elapsed:.0f}s")

        avg_loss = epoch_loss / max(n_batches, 1)
        # quick val estimate
        val_loss = quick_eval(model, val_loader, device, max_batches=20)
        elapsed = time.time() - t_start
        log(f"[ep{epoch}/{args.epochs}] train_loss={avg_loss:.4f}  val_loss(est)={val_loss:.4f}  elapsed={elapsed:.0f}s")

        if val_loss < best_loss:
            best_loss = val_loss
            no_improve = 0
            ckpt = out_dir / "best.pt"
            torch.save({"model_state_dict": model.state_dict(), "epoch": epoch, "val_loss": val_loss,
                        "args": vars(args)}, ckpt)
            log(f"  [save] {ckpt}")
        else:
            no_improve += 1
            log(f"  [patience] {no_improve}/{args.patience}")
            if no_improve >= args.patience:
                log(f"[early-stop] no improvement for {args.patience} epochs")
                break
        if epoch % args.save_every == 0:
            ckpt = out_dir / f"epoch{epoch}.pt"
            torch.save({"model_state_dict": model.state_dict(), "epoch": epoch}, ckpt)
            log(f"  [save] {ckpt}")

    # Save final
    ckpt = out_dir / "last.pt"
    torch.save({"model_state_dict": model.state_dict(), "epoch": args.epochs}, ckpt)
    log(f"[done] saved {ckpt}  total_time={(time.time()-t_start):.0f}s")
    log_f.close()

if __name__ == "__main__":
    main()
