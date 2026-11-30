"""Varifocal Loss (VFL) for YOLO26x — Route B (monkey-patch self.bce).

Replaces BCEWithLogitsLoss in v8DetectionLoss with VarifocalLoss while keeping
the exact same call site and signature. This is the smallest possible diff that
preserves all of Ultralytics' existing gradient semantics (target_scores_sum
normalization, class weights, cls gain).

Why Route B (5 LOC) over Route A (50 LOC):
  - The call site is `self.bce(pred_scores, target_scores.to(dtype))` — a
    two-arg tensor call with reduction="none". VFL's forward signature is
    (pred_score, gt_score, label). We wrap self.bce to call VFL internally
    with `label = (target_scores > 0).float()`.
  - The target_scores tensor already carries IoU-weighted soft labels (TAL
    produces them in [0, 1]); the VFL weight term `gt_score * label` extracts
    the IoU signal for foreground anchors.
  - All surrounding logic (target_scores_sum, class_weights, cls gain) is
    untouched.

Wiring:
  NWDE2ELoss pattern — see models/nwd_loss.py. Use models.vfl_loss in train.py
  PHASE_MODEL via a DetectionModel subclass that returns VFLE2ELoss /
  VFLDetectionLoss.

Refs:
  - Zhang et al., "VarifocalNet: An IoU-aware Dense Object Detector" (CVPR 2021)
  - Ultralytics VarifocalLoss: ultralytics/utils/loss.py L22
  - TaskAlignedAssigner: ultralytics/utils/tal.py (soft target_scores)
"""

import torch
import torch.nn as nn
from torch.cuda.amp import autocast

from ultralytics.nn.tasks import DetectionModel
from ultralytics.utils.loss import E2ELoss, VarifocalLoss, v8DetectionLoss
import logging

logger = logging.getLogger(__name__)
# Defaults from VarifocalNet paper; tunable via CLI in train.py
VFL_GAMMA: float = 2.0
VFL_ALPHA: float = 0.75

class _VFLBCEWrapper(nn.Module):
    """Drop-in replacement for nn.BCEWithLogitsLoss(reduction="none") that
    actually calls VarifocalLoss. Same call signature as BCE: forward(pred, target).
    """

    def __init__(self, gamma: float = VFL_GAMMA, alpha: float = VFL_ALPHA):
        super().__init__()
        self.vfl = VarifocalLoss(gamma=gamma, alpha=alpha)

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        # target already in [0, 1] from TAL (IoU-weighted soft labels).
        # label is foreground mask: target > 0 means assigned to a GT.
        label = (target > 0).float()
        # VFL.forward returns scalar; we need per-element loss for the existing
        # .sum() / target_scores_sum reduction in v8DetectionLoss. Re-derive
        # the per-element weight here so the reduction works.
        with autocast(enabled=False):
            weight = self.vfl.alpha * pred.float().sigmoid().pow(self.vfl.gamma) * (1 - label) + target.float() * label
            bce = torch.nn.functional.binary_cross_entropy_with_logits(
                pred.float(), target.float(), reduction="none"
            )
            per_element = bce * weight
        return per_element

class VFLDetectionLoss(v8DetectionLoss):
    """v8DetectionLoss with BCE replaced by VarifocalLoss."""

    def __init__(self, model, tal_topk: int = 10, tal_topk2: int | None = None):
        super().__init__(model, tal_topk, tal_topk2)
        # Ponytail: monkey-patch only self.bce — keep all other v8DetectionLoss
        # logic intact (target_scores_sum, class_weights, cls gain).
        self.bce = _VFLBCEWrapper(gamma=VFL_GAMMA, alpha=VFL_ALPHA).to(self.device)

class VFLE2ELoss(E2ELoss):
    """E2ELoss with loss_fn=VFLDetectionLoss. Pass to DetectionModel.init_criterion."""

    def __init__(self, model, tal_topk: int = 10, tal_topk2: int | None = None):
        super().__init__(model, loss_fn=VFLDetectionLoss)

class VFLDetectionModel(DetectionModel):
    """DetectionModel whose criterion uses VarifocalLoss instead of BCE."""

    def init_criterion(self):
        return VFLE2ELoss(self) if getattr(self, "end2end", False) else VFLDetectionLoss(self)

def _self_test() -> None:
    """VFL smoke: well-classified preds should give LOWER loss than random."""
    torch.manual_seed(0)
    pred = torch.tensor([[2.0, -1.0], [0.5, 1.5], [-0.5, 0.8]])  # (3, 2)
    target = torch.tensor([[1.0, 0.0], [1.0, 0.0], [0.0, 1.0]])
    wrapper = _VFLBCEWrapper(gamma=2.0, alpha=0.75)
    loss = wrapper(pred, target)
    assert loss.shape == pred.shape, f"per-element shape: {loss.shape}"
    # Sanity: all non-negative (weight is non-negative for any pred/target in [0,1])
    assert (loss >= 0).all(), f"VFL loss must be non-negative, got min={loss.min().item()}"
    # Sanity: a "perfect" pred (very high for positive targets, very low for negatives)
    # should have lower loss than a "random" pred.
    perfect_pred = torch.tensor([[5.0, -5.0], [5.0, -5.0], [-5.0, 5.0]])
    perfect_loss = wrapper(perfect_pred, target).sum().item()
    random_loss = wrapper(pred, target).sum().item()
    assert perfect_loss < random_loss, (
        f"perfect ({perfect_loss:.4f}) should beat random ({random_loss:.4f})"
    )
    logger.info(
        f"VFL self-test OK: per_element shape={tuple(loss.shape)}, "
        f"perfect_loss={perfect_loss:.4f} < random_loss={random_loss:.4f}"
    )

    # Class-weighted sanity: ensure .sum() reduction still works the way
    # v8DetectionLoss expects (loss / target_scores_sum).
    pred_g = torch.tensor(
        [[2.0, -1.0], [0.5, 1.5], [-0.5, 0.8]], requires_grad=True
    )
    loss_g = wrapper(pred_g, target)
    target_scores_sum = target.sum().clamp(min=1)
    norm = loss_g.sum() / target_scores_sum
    assert norm.requires_grad, "VFL loss must stay in the autograd graph for backprop"
    norm.backward()
    assert pred_g.grad is not None and pred_g.grad.abs().sum() > 0, "VFL must produce non-zero gradients"
    logger.info(f"VFL gradient check OK: normalized loss={norm.item():.4f}, grad_sum={pred_g.grad.abs().sum().item():.4f}")

if __name__ == "__main__":
    _self_test()
