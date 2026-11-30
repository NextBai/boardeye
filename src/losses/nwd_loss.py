"""NWD (Normalized Wasserstein Distance) box loss for YOLO26x.

Drop-in replacement for Ultralytics CIoU box loss. Three injection layers:
  - NWDBboxLoss           : subclasses BboxLoss, swaps bbox_iou(CIoU) -> NWD
  - NWDDetectionLoss      : subclasses v8DetectionLoss, uses NWDBboxLoss
  - NWDE2ELoss            : subclasses E2ELoss, wires loss_fn=NWDDetectionLoss

Wire via custom trainer: YOLO(...).train(trainer=NWDTrainer) where
NWDTrainer.get_model() returns a DetectionModel whose init_criterion()
returns NWDE2ELoss. See train.py.

Refs (verified 2026-07-23):
  - Wang et al., "A Normalized Gaussian Wasserstein Distance for Tiny
    Object Detection" (NWD original). W2 between axis-aligned Gaussian
    boxes; NWD = exp(-sqrt(W2)/C).
  - PCB SOTA usage: SME-YOLO / PCB-YOLO / FDDC-YOLO all adopt NWD for
    sub-30px tiny defect localization.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from ultralytics.nn.tasks import DetectionModel
from ultralytics.utils.loss import BboxLoss, E2ELoss, v8DetectionLoss
from ultralytics.utils.metrics import bbox_iou

from .iou_losses import MPDIoUDetectionLoss, WIoUDetectionLoss
from .supcon_head import SupConHead, supcon_loss
import logging

logger = logging.getLogger(__name__)
# NWD normalization constant C (in anchor-space pixels, post-stride).
# Original NWD paper: C dataset-dependent; PCB tiny bboxes in anchor space
# are ~1-10px, C=4.0 matches common PCB-YOLO configs. Tunable via CLI.
NWD_C: float = 4.0

# NWD-IoU blending weight α (2026 PCB paper default α=0.5).
# L = α * L_NWD + (1-α) * L_IoU.
NWD_IOU_ALPHA: float = 0.5

# Default SupCon loss weight λ. Blueprint starts at 0.1; grid [0.05,0.1,0.2,0.5].
LAMBDA_SUPCON: float = 0.1

def nwd(pred_xyxy: torch.Tensor, target_xyxy: torch.Tensor, c: float = NWD_C) -> torch.Tensor:
    """Normalized Wasserstein Distance between pred/gt boxes (xyxy), range (0, 1].

    Models each box as an axis-aligned 2D Gaussian N(mu, diag((w/2)^2, (h/2)^2)).
    W2 = ||d_mu||^2 + ||d_sqrt_sigma||_F^2  (closed form for diagonals).
    NWD = exp(-sqrt(W2) / c).  1.0 = perfect overlap.
    """
    # xyxy -> xywh (center + size)
    pred_cx = (pred_xyxy[..., 0] + pred_xyxy[..., 1]) / 2.0
    pred_cy = (pred_xyxy[..., 2] + pred_xyxy[..., 3]) / 2.0
    pred_w = (pred_xyxy[..., 1] - pred_xyxy[..., 0]).clamp(min=0.0)
    pred_h = (pred_xyxy[..., 3] - pred_xyxy[..., 2]).clamp(min=0.0)

    gt_cx = (target_xyxy[..., 0] + target_xyxy[..., 1]) / 2.0
    gt_cy = (target_xyxy[..., 2] + target_xyxy[..., 3]) / 2.0
    gt_w = (target_xyxy[..., 1] - target_xyxy[..., 0]).clamp(min=0.0)
    gt_h = (target_xyxy[..., 3] - target_xyxy[..., 2]).clamp(min=0.0)

    # W2 = center L2^2 + (1/4) * size L2^2  (sqrt-sigma Frobenius for diagonals)
    w2 = (pred_cx - gt_cx) ** 2 + (pred_cy - gt_cy) ** 2
    w2 = w2 + ((pred_w - gt_w) ** 2 + (pred_h - gt_h) ** 2) / 4.0
    return torch.exp(-torch.sqrt(w2.clamp(min=0.0) + 1e-9) / c)

class NWDBboxLoss(BboxLoss):
    """BboxLoss with CIoU replaced by NWD. DFL untouched."""

    def forward(
        self,
        pred_dist: torch.Tensor,
        pred_bboxes: torch.Tensor,
        anchor_points: torch.Tensor,
        target_bboxes: torch.Tensor,
        target_scores: torch.Tensor,
        target_scores_sum: torch.Tensor,
        fg_mask: torch.Tensor,
        imgsz: torch.Tensor,
        stride: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        weight = target_scores.sum(-1)[fg_mask].unsqueeze(-1)
        # ponytail: bbox_iou returns (N,1); nwd returns (N,). unsqueeze to (N,1) so
        # (1-iou)*weight stays (N,1) — without this it broadcasts to (N,N) and inflates
        # loss by ~N× (smoke showed box_loss=61 vs CIoU's 2.0).
        iou = nwd(pred_bboxes[fg_mask], target_bboxes[fg_mask], c=NWD_C).unsqueeze(-1)
        loss_iou = ((1.0 - iou) * weight).sum() / target_scores_sum

        # DFL loss (unchanged from BboxLoss)
        if self.dfl_loss:
            from ultralytics.utils.tal import bbox2dist

            target_ltrb = bbox2dist(anchor_points, target_bboxes, self.dfl_loss.reg_max - 1)
            loss_dfl = self.dfl_loss(pred_dist[fg_mask].view(-1, self.dfl_loss.reg_max), target_ltrb[fg_mask]) * weight
            loss_dfl = loss_dfl.sum() / target_scores_sum
        else:
            from ultralytics.utils.tal import bbox2dist

            target_ltrb = bbox2dist(anchor_points, target_bboxes) * stride
            target_ltrb[..., 0::2] /= imgsz[1]
            target_ltrb[..., 1::2] /= imgsz[0]
            pred_dist = pred_dist * stride
            pred_dist[..., 0::2] /= imgsz[1]
            pred_dist[..., 1::2] /= imgsz[0]
            loss_dfl = F.l1_loss(pred_dist[fg_mask], target_ltrb[fg_mask], reduction="none").mean(-1, keepdim=True) * weight
            loss_dfl = loss_dfl.sum() / target_scores_sum

        return loss_iou, loss_dfl

class NWDDetectionLoss(v8DetectionLoss):
    """v8DetectionLoss with bbox_loss swapped to NWDBboxLoss."""

    def __init__(self, model, tal_topk: int = 10, tal_topk2: int | None = None):
        super().__init__(model, tal_topk=tal_topk, tal_topk2=tal_topk2)
        self.bbox_loss = NWDBboxLoss(self.reg_max).to(self.device)

class NWDE2ELoss(E2ELoss):
    """E2ELoss (YOLO26) with loss_fn=NWDDetectionLoss. Pass to DetectionModel.init_criterion."""

    def __init__(self, model, tal_topk: int = 10, tal_topk2: int | None = None):
        # E2ELoss.__init__ signature is (model, loss_fn=v8DetectionLoss); we fix loss_fn.
        super().__init__(model, loss_fn=NWDDetectionLoss)

class NWDDetectionModel(DetectionModel):
    """DetectionModel whose criterion uses NWD box loss instead of CIoU.

    Kept in nwd_loss.py so the class is importable by both train.py and
    eval_perclass.py (the latter needs it to unpickle best.pt checkpoints).
    """

    def init_criterion(self):
        return NWDE2ELoss(self) if getattr(self, "end2end", False) else NWDDetectionLoss(self)

class NWDIoUBboxLoss(BboxLoss):
    """BboxLoss with CIoU replaced by NWD-IoU blend (2026 PCB paper).

    L = α * (1 - NWD) + (1 - α) * (1 - IoU). DFL untouched.
    """

    def forward(
        self,
        pred_dist: torch.Tensor,
        pred_bboxes: torch.Tensor,
        anchor_points: torch.Tensor,
        target_bboxes: torch.Tensor,
        target_scores: torch.Tensor,
        target_scores_sum: torch.Tensor,
        fg_mask: torch.Tensor,
        imgsz: torch.Tensor,
        stride: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        weight = target_scores.sum(-1)[fg_mask].unsqueeze(-1)
        p = pred_bboxes[fg_mask]
        g = target_bboxes[fg_mask]

        nwd_term = 1.0 - nwd(p, g, c=NWD_C).unsqueeze(-1)
        iou_term = 1.0 - bbox_iou(p, g, xywh=False, CIoU=False).clamp(min=0.0)
        loss_iou = ((NWD_IOU_ALPHA * nwd_term + (1.0 - NWD_IOU_ALPHA) * iou_term) * weight).sum() / target_scores_sum

        # DFL loss (unchanged from BboxLoss)
        if self.dfl_loss:
            from ultralytics.utils.tal import bbox2dist

            target_ltrb = bbox2dist(anchor_points, target_bboxes, self.dfl_loss.reg_max - 1)
            loss_dfl = self.dfl_loss(pred_dist[fg_mask].view(-1, self.dfl_loss.reg_max), target_ltrb[fg_mask]) * weight
            loss_dfl = loss_dfl.sum() / target_scores_sum
        else:
            from ultralytics.utils.tal import bbox2dist

            target_ltrb = bbox2dist(anchor_points, target_bboxes) * stride
            target_ltrb[..., 0::2] /= imgsz[1]
            target_ltrb[..., 1::2] /= imgsz[0]
            pred_dist = pred_dist * stride
            pred_dist[..., 0::2] /= imgsz[1]
            pred_dist[..., 1::2] /= imgsz[0]
            loss_dfl = F.l1_loss(pred_dist[fg_mask], target_ltrb[fg_mask], reduction="none").mean(-1, keepdim=True) * weight
            loss_dfl = loss_dfl.sum() / target_scores_sum

        return loss_iou, loss_dfl

class NWDIoUDetectionLoss(v8DetectionLoss):
    """v8DetectionLoss with bbox_loss swapped to NWDIoUBboxLoss."""

    def __init__(self, model, tal_topk: int = 10, tal_topk2: int | None = None):
        super().__init__(model, tal_topk=tal_topk, tal_topk2=tal_topk2)
        self.bbox_loss = NWDIoUBboxLoss(self.reg_max).to(self.device)

class NWDIoUE2ELoss(E2ELoss):
    """E2ELoss with loss_fn=NWDIoUDetectionLoss."""

    def __init__(self, model, tal_topk: int = 10, tal_topk2: int | None = None):
        super().__init__(model, loss_fn=NWDIoUDetectionLoss)

class NWDIoUDetectionModel(DetectionModel):
    """DetectionModel whose criterion uses NWD-IoU box loss."""

    def init_criterion(self):
        return NWDIoUE2ELoss(self) if getattr(self, "end2end", False) else NWDIoUDetectionLoss(self)

class SupConAuxLoss:
    """Mixin: add lightweight supervised contrastive auxiliary loss on P3 backbone features.

    Must be combined with a v8DetectionLoss subclass so that super().__init__
    sets up bbox_loss/cls_loss. SupCon head is train-only (criterion submodule,
    not part of saved model).

    Implementation: sample ONE P3 feature vector per GT box (center point) so
    memory/compute stays bounded regardless of number of foreground anchors.
    """

    def __init__(self, model, tal_topk: int = 10, tal_topk2: int | None = None):
        super().__init__(model, tal_topk=tal_topk, tal_topk2=tal_topk2)
        self.lambda_supcon = LAMBDA_SUPCON
        self.supcon_head: SupConHead | None = None

    def _compute_supcon(self, preds, batch):
        f0 = preds["feats"][0]  # P3 feature map (B, C, H, W)
        B, C, H, W = f0.shape

        if self.supcon_head is None:
            self.supcon_head = SupConHead(in_ch=C).to(self.device)

        bboxes = batch["bboxes"]  # (N, 4) normalized xyxy
        labels = batch["cls"].long().squeeze(-1)  # (N,)
        b_idx = batch["batch_idx"].long().squeeze(-1)  # (N,)

        valid = bboxes.sum(dim=1) > 0.0
        if valid.sum() < 2:
            return None
        bboxes = bboxes[valid]
        labels = labels[valid]
        b_idx = b_idx[valid]

        # Convert normalized xyxy to image-space centers, then to P3 cell coords.
        imgsz_wh = torch.tensor([W, H], device=self.device, dtype=bboxes.dtype) * self.stride[0]
        xyxy = bboxes * imgsz_wh[[0, 1, 0, 1]]
        cx = (xyxy[:, 0] + xyxy[:, 2]) / 2.0
        cy = (xyxy[:, 1] + xyxy[:, 3]) / 2.0
        cx_p3 = cx / self.stride[0]
        cy_p3 = cy / self.stride[0]

        grid = torch.stack(
            (cx_p3 / (W - 1) * 2 - 1, cy_p3 / (H - 1) * 2 - 1), dim=-1
        ).view(-1, 1, 1, 2)
        features = F.grid_sample(
            f0[b_idx], grid, mode="bilinear", align_corners=True, padding_mode="zeros"
        )
        features = features.view(-1, C)

        z = self.supcon_head(features)
        return supcon_loss(z, labels)

    def loss(self, preds, batch):
        """Return total loss (box+cls+l1 + λ·supcon) and detached loss dict."""
        loss, loss_detach = super().loss(preds, batch)
        supcon = self._compute_supcon(preds, batch)
        if supcon is not None:
            total = loss.sum() + self.lambda_supcon * supcon
            loss_detach["supcon_loss"] = supcon.detach()
        else:
            total = loss.sum()
        return total, loss_detach

# SupCon + each box-loss base. Explicit module-level classes so checkpoints pickle.
class SupConNWDDetectionLoss(SupConAuxLoss, NWDDetectionLoss):
    """NWD box loss + SupCon auxiliary."""

class SupConDetectionLoss(SupConAuxLoss, v8DetectionLoss):
    """Stock CIoU box loss + SupCon auxiliary."""

class SupConWIoUDetectionLoss(SupConAuxLoss, WIoUDetectionLoss):
    """WIoU v3 box loss + SupCon auxiliary."""

class SupConMPDIoUDetectionLoss(SupConAuxLoss, MPDIoUDetectionLoss):
    """MPDIoU box loss + SupCon auxiliary."""

class SupConNWDE2ELoss(E2ELoss):
    def __init__(self, model, tal_topk: int = 10, tal_topk2: int | None = None):
        super().__init__(model, loss_fn=SupConNWDDetectionLoss)

class SupConE2ELoss(E2ELoss):
    def __init__(self, model, tal_topk: int = 10, tal_topk2: int | None = None):
        super().__init__(model, loss_fn=SupConDetectionLoss)

class SupConWIoUE2ELoss(E2ELoss):
    def __init__(self, model, tal_topk: int = 10, tal_topk2: int | None = None):
        super().__init__(model, loss_fn=SupConWIoUDetectionLoss)

class SupConMPDIoUE2ELoss(E2ELoss):
    def __init__(self, model, tal_topk: int = 10, tal_topk2: int | None = None):
        super().__init__(model, loss_fn=SupConMPDIoUDetectionLoss)

class SupConNWDDetectionModel(DetectionModel):
    def init_criterion(self):
        return SupConNWDE2ELoss(self) if getattr(self, "end2end", False) else SupConNWDDetectionLoss(self)

class SupConDetectionModel(DetectionModel):
    """DetectionModel with stock CIoU + SupCon auxiliary (train-only)."""

    def init_criterion(self):
        return SupConE2ELoss(self) if getattr(self, "end2end", False) else SupConDetectionLoss(self)

class SupConWIoUDetectionModel(DetectionModel):
    """DetectionModel with WIoU v3 + SupCon auxiliary (train-only)."""

    def init_criterion(self):
        return SupConWIoUE2ELoss(self) if getattr(self, "end2end", False) else SupConWIoUDetectionLoss(self)

class SupConMPDIoUDetectionModel(DetectionModel):
    """DetectionModel with MPDIoU + SupCon auxiliary (train-only)."""

    def init_criterion(self):
        return SupConMPDIoUE2ELoss(self) if getattr(self, "end2end", False) else SupConMPDIoUDetectionLoss(self)

def _self_test() -> None:
    """Hermetic check: NWD is 1.0 for identical boxes, <1 for shifted, symmetric."""
    import torch

    a = torch.tensor([[10.0, 10.0, 20.0, 20.0]])  # cx15 cy15 w10 h10
    same = nwd(a, a).item()
    shifted = nwd(a, torch.tensor([[12.0, 12.0, 22.0, 22.0]])).item()  # +2px center
    grown = nwd(a, torch.tensor([[10.0, 10.0, 30.0, 30.0]])).item()  # w/h +10
    # ponytail: identical boxes hit sqrt(0+1e-9) -> exp ~= 0.99999, float epsilon not a bug.
    assert abs(same - 1.0) < 1e-3, f"identical boxes must give NWD~=1.0, got {same}"
    assert 0.0 < shifted < 1.0, f"shifted must be in (0,1), got {shifted}"
    assert 0.0 < grown < 1.0, f"grown must be in (0,1), got {grown}"
    # symmetry: NWD(a,b) == NWD(b,a)
    b = torch.tensor([[13.0, 11.0, 21.0, 23.0]])
    assert abs(nwd(a, b).item() - nwd(b, a).item()) < 1e-7, "NWD must be symmetric"
    # farther box -> lower NWD (monotonic)
    far = nwd(a, torch.tensor([[50.0, 50.0, 60.0, 60.0]])).item()
    assert far < shifted, f"farther box should have lower NWD ({far} vs {shifted})"
    logger.info(f"NWD self-test OK: identical={same:.6f} shifted={shifted:.4f} grown={grown:.4f} far={far:.4f}")

    # SupCon grid sanity: TAL anchor points are feature-cell coords; mapping to
    # grid_sample [-1, 1] must span the full P3 feature map, not collapse to corner.
    H, W = 80, 80
    y = torch.arange(0.5, H, 1.0)
    x = torch.arange(0.5, W, 1.0)
    yy, xx = torch.meshgrid(y, x, indexing="ij")
    anchors = torch.stack((xx, yy), dim=-1).view(-1, 2)
    grid_x = anchors[:, 0] / (W - 1) * 2 - 1
    grid_y = anchors[:, 1] / (H - 1) * 2 - 1
    assert abs(grid_x.min().item() + 1.0) < 0.02, "left grid edge must be ~-1"
    assert abs(grid_x.max().item() - 1.0) < 0.02, "right grid edge must be ~1"
    assert abs(grid_y.min().item() + 1.0) < 0.02, "top grid edge must be ~-1"
    assert abs(grid_y.max().item() - 1.0) < 0.02, "bottom grid edge must be ~1"
    logger.info(f"SupCon grid sanity OK: range [{grid_x.min():.3f}, {grid_x.max():.3f}] x [{grid_y.min():.3f}, {grid_y.max():.3f}]")

if __name__ == "__main__":
    _self_test()
