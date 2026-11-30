"""Supervised Contrastive (SupCon) auxiliary loss for YOLO26x PCB detection.

Train-only projection head on backbone features + SupCon loss. Targets:
  - SC↔SP visual confusion (pull same-class features together, push apart)
  - rare-class ROI-reuse overfitting (stronger feature discrimination)

This module provides the projection head and the pure SupCon loss. Feature
gathering from assigned anchors lives next to the loss that consumes it
(nwd_loss.py) so the coordinate alignment has direct access to the task-aligned
assigner outputs (fg_mask, target_gt_idx, gt_labels) and backbone feats.

Ref (verified 2026-07-23): Khosla et al., "Supervised Contrastive Learning"
(NeurIPS 2020). IEEE TIM 2024 verified SupCon on surface-defect features.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import logging

logger = logging.getLogger(__name__)
PROJ_DIM: int = 128
TEMPERATURE: float = 0.1

class SupConHead(nn.Module):
    """Projection head on backbone features for supervised contrastive loss.

    Maps a backbone feature vector (channel dim C) to a unit-norm embedding
    of PROJ_DIM. Train-only: discarded at inference (zero deploy cost).
    """

    def __init__(self, in_ch: int, proj_dim: int = PROJ_DIM):
        super().__init__()
        self.proj = nn.Sequential(
            nn.Linear(in_ch, in_ch),
            nn.ReLU(inplace=True),
            nn.Linear(in_ch, proj_dim),
        )

    def forward(self, feat: torch.Tensor) -> torch.Tensor:
        """feat: (N, C) -> (N, proj_dim) L2-normalized."""
        return F.normalize(self.proj(feat), dim=-1)

def supcon_loss(z: torch.Tensor, labels: torch.Tensor, temperature: float = TEMPERATURE) -> torch.Tensor:
    """Supervised contrastive loss (Khosla et al. 2020).

    Args:
        z: (N, D) L2-normalized embeddings.
        labels: (N,) integer class labels.
        temperature: softmax temperature τ.
    Returns:
        scalar loss. 0 if no class has >=2 samples (nothing to contrast).
    """
    device = z.device
    n = z.shape[0]
    if n < 2:
        return z.new_zeros(())

    sim = z @ z.t() / temperature
    mask_self = torch.eye(n, dtype=torch.bool, device=device)
    sim.masked_fill_(mask_self, -1e4)

    labels = labels.view(-1, 1)
    pos_mask = (labels == labels.t()) & ~mask_self

    has_pos = pos_mask.sum(1) > 0
    if not has_pos.any():
        return z.new_zeros(())

    log_prob = sim - torch.logsumexp(sim, dim=1, keepdim=True)
    pos_count = pos_mask.sum(1).clamp(min=1)
    mean_log_prob_pos = (log_prob * pos_mask.float()).sum(1) / pos_count

    return -mean_log_prob_pos[has_pos].mean()

def _self_test() -> None:
    """Check SupCon loss: same-class collapse -> low loss, mixed -> higher."""
    torch.manual_seed(0)
    head = SupConHead(in_ch=64, proj_dim=32)
    feat = torch.randn(8, 64)
    feat[:4] += 3.0
    feat[4:] -= 3.0
    labels = torch.tensor([0, 0, 0, 0, 1, 1, 1, 1])
    loss_clustered = supcon_loss(head(feat), labels).item()

    labels_bad = torch.tensor([0, 1, 0, 1, 0, 1, 0, 1])
    loss_mixed = supcon_loss(head(feat), labels_bad).item()

    assert loss_clustered < loss_mixed, (
        f"clustered ({loss_clustered:.4f}) should be < mixed ({loss_mixed:.4f})"
    )
    assert supcon_loss(head(feat)[:1], labels[:1]).item() == 0.0
    assert supcon_loss(head(feat), torch.arange(8)).item() == 0.0
    logger.info(f"SupCon self-test OK: clustered={loss_clustered:.4f} mixed={loss_mixed:.4f}")

if __name__ == "__main__":
    _self_test()
