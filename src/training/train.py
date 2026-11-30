"""PCB defect detection training entrypoint (YOLO26x).

Phases (per docs/plan.md):
  baseline : pure YOLO26x + CIoU  (P1 reference)
  nwd      : YOLO26x + NWD box loss (P2)

Usage:
  python train.py --phase baseline --epochs 1 --smoke      # pipeline check
  python train.py --phase baseline --epochs 100            # full P1
  python train.py --phase nwd --epochs 100                 # full P2

Original DsPCBSD+ never touched; reads DsPCBSD+_aug/ (balanced 1.11x),
val stays original-only for honest eval (see data.yaml).
"""

import argparse
import sys
from pathlib import Path

import torch
from ultralytics import YOLO
from ultralytics.models.yolo.detect import DetectionTrainer
from ultralytics.utils import RANK

# Custom losses live in src/losses/ -- use package-relative imports.
# When run as `python src/training/train.py`, the parent src/ dir must be on sys.path.
ROOT = Path(__file__).resolve().parent.parent.parent
_SRC = Path(__file__).resolve().parent.parent  # src/
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from losses import nwd_loss
from losses.iou_losses import MPDIoUDetectionModel, WIoUDetectionModel
from losses.nwd_loss import (
    NWDIoUDetectionModel,
    NWDDetectionModel,
    SupConDetectionModel,
    SupConMPDIoUDetectionModel,
    SupConWIoUDetectionModel,
)
from losses.vfl_loss import VFLDetectionModel
import logging

logger = logging.getLogger(__name__)
def _resolve_data_yaml() -> str:
    """Generate an absolute-path yaml so ultralytics finds the dataset
    regardless of where the project lives (the bundled yaml uses
    relative paths that trip ultralytics' path resolver on Windows
    paths with non-ASCII directory names).

    ponytail: original DsPCBSD+_aug/data.yaml is left untouched —
    we write a sibling `.resolved.yaml` next to it.
    """
    import yaml
    src = ROOT / "DsPCBSD+_aug" / "data.yaml"
    cfg = yaml.safe_load(src.read_text(encoding="utf-8"))
    # Rewrite to absolute paths anchored at the actual project root.
    cfg["path"] = str(ROOT).replace("\\", "/")
    cfg["train"] = "DsPCBSD+_aug/train.txt"
    cfg["val"] = "DsPCBSD+/Data_YOLO/images/val"
    dst = ROOT / "DsPCBSD+_aug" / ".resolved.yaml"
    dst.write_text(
        yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True),
        encoding="utf-8",
    )
    return str(dst)

DATA = _resolve_data_yaml()
DEFAULT_MODEL = str(ROOT / "weights" / "yolo26x.pt")
# phase -> custom DetectionModel (None = stock Ultralytics CIoU baseline).
PHASE_MODEL = {
    "baseline": None,
    "nwd": NWDDetectionModel,
    "nwdiou": NWDIoUDetectionModel,
    "wiou": WIoUDetectionModel,
    "mpdiou": MPDIoUDetectionModel,
    "supcon_baseline": SupConDetectionModel,
    "supcon_wiou": SupConWIoUDetectionModel,
    "supcon_mpdiou": SupConMPDIoUDetectionModel,
    "vfl": VFLDetectionModel,
}

def make_trainer(model_cls):
    """Build a DetectionTrainer subclass that instantiates the given model class."""

    class _Trainer(DetectionTrainer):
        def get_model(self, cfg=None, weights=None, verbose=True):
            model = model_cls(cfg, nc=self.data["nc"], verbose=verbose and RANK == -1)
            if weights:
                model.load(weights)
            return model

        def get_dataloader(self, dataset_path, batch_size, mode="train", rank=-1):
            # ponytail: NVMe SSD + Ultra 9 285 → prefetch_factor 4 keeps GPU fed.
            # persistent_workers (set by Ultralytics >=8.3) avoids per-epoch fork cost.
            # rank arg added in ultralytics 8.4.x for DDP; single-GPU ignores it.
            loader = super().get_dataloader(dataset_path, batch_size, mode=mode, rank=rank)
            if hasattr(loader, "prefetch_factor") and loader.num_workers and loader.num_workers > 0:
                loader.prefetch_factor = 4
            return loader

    return _Trainer

def build_args(args: argparse.Namespace) -> dict:
    # RTX 5090 optimizations (profiled 2026-07-23):
    # - cache=disk: load 11972 imgs once, eliminate per-epoch re-read (NVMe).
    # - batch16 + nbs64: Ultralytics auto-accumulates nbs/batch=4 grad steps
    #   for effective batch 64. batch32 hit 96.7% VRAM (no headroom for
    #   NWD/SupCon); batch16 frees ~10GB for the SupCon head.
    # - workers12: Ultra 9 285 has 24 cores; 12 keeps dataloader fed at batch16.
    # - optimizer=AdamW: auto picked this anyway; fix it for reproducibility.
    # - compile=True: torch.compile kernel fusion (profiled stable on YOLO26x).
    # - amp=True: BF16/FP16 mixed precision via Ultralytics AMP (default on).
    return dict(
        data=DATA,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        nbs=64,
        workers=args.workers,
        device=0,
        cache=args.cache,
        optimizer="AdamW",
        compile=args.compile,
        name=args.name,
        patience=args.patience,
        seed=42,
        pretrained=True,
        verbose=True,
    )

def main() -> None:
    p = argparse.ArgumentParser(description="PCB YOLO26x training")
    p.add_argument("--phase", choices=list(PHASE_MODEL.keys()), default="baseline")
    p.add_argument("--model", type=str, default=DEFAULT_MODEL, help="model yaml or checkpoint (e.g. yolo26x.pt or yolo26x_p2.yaml)")
    p.add_argument("--weights", type=str, default=None, help="optional pretrained weights to load into --model (e.g. yolo26x.pt)")
    p.add_argument("--data", type=str, default=None, help="optional dataset yaml path (default: auto-resolved DsPCBSD+_aug/.resolved.yaml). For 5-fold, point to fold_N_origval.yaml.")
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--lr", type=float, default=1e-3, help="initial learning rate (Ultralytics default; tune per phase)")
    p.add_argument("--workers", type=int, default=2, help="safest on 64GB RAM (>8 needs cache=disk, see assert below)")
    p.add_argument("--patience", type=int, default=30)
    p.add_argument("--compile", action=argparse.BooleanOptionalAction, default=False, help="torch.compile off by default; trades 2-3GB VRAM for <1% epoch gain on stable baseline")
    p.add_argument("--cache", choices=["disk", "ram"], default="disk", help="image cache mode")
    p.add_argument("--nwd-c", type=float, default=nwd_loss.NWD_C, help="NWD normalization constant C (anchor-space pixels)")
    p.add_argument("--lambda-supcon", type=float, default=nwd_loss.LAMBDA_SUPCON, help="SupCon auxiliary loss weight λ")
    p.add_argument("--name", type=str, default=None)
    p.add_argument("--distill-model", type=str, default=None, help="teacher checkpoint for knowledge distillation (Ultralytics official API)")
    args = p.parse_args()

    args.name = args.name or f"yolo26x_{args.phase}"

    # smoke: tiny run to validate the full pipeline before committing hours.
    if args.epochs <= 1:
        args.name = f"{args.name}_smoke"

    assert torch.cuda.is_available(), "CUDA required — RTX 5090 expected"
    assert "sm_120" in str(torch.cuda.get_arch_list()), "sm_120 (RTX 5090) required"

    # Resolve dataset yaml: --data if provided, else the auto-generated .resolved.yaml.
    train_data = args.data if args.data else DATA

    # ponytail: prevent the known cache=ram + workers>=8 spawn-OOM combo on 64GB RAM.
    #   safe: --cache ram --workers 2   (data in RAM, low fork pressure)
    #   safe: --cache disk --workers 8+ (NVMe streaming, parallel decode)
    if args.cache == "ram" and args.workers >= 8:
        raise SystemExit(
            f"REFUSE: cache=ram + workers={args.workers} → known OOM on 64GB RAM "
            f"(see DELIVERY_SUMMARY risks). Use --cache disk with workers>=8, "
            f"or keep cache=ram with workers<=2."
        )

    # ponytail: module-level hyperparameters must be set before trainer instantiation.
    if args.phase == "nwd":
        nwd_loss.NWD_C = args.nwd_c
    if args.phase.startswith("supcon"):
        nwd_loss.LAMBDA_SUPCON = args.lambda_supcon

    model = YOLO(args.model)
    if args.weights:
        model.load(args.weights)
    train_args = build_args(args)
    if args.data:
        train_args["data"] = args.data  # override the default resolved.yaml
    if args.distill_model:
        train_args["distill_model"] = args.distill_model
    model_cls = PHASE_MODEL[args.phase]
    if model_cls is not None:
        train_args["trainer"] = make_trainer(model_cls)
    logger.info(f"[train] model={args.model} weights={args.weights} phase={args.phase} nwd_c={nwd_loss.NWD_C} lambda_supcon={nwd_loss.LAMBDA_SUPCON} name={args.name}")
    model.train(**train_args)

if __name__ == "__main__":
    main()
