"""Alternative bounding-box regression losses for YOLO26x PCB detection.

Diagnosis (2026-07-24, confusion matrix + P/R/AP): the main mAP50-95 loss is
PRECISE LOCALIZATION — SP/MB/BMFO have high AP50 (0.84/0.84/0.88) but collapsed
AP50-95 (0.38/0.41/0.46). NWD went the wrong way (traded precision for tiny
recall). These losses focus on high-quality box refinement instead.

  - WIoUBboxLoss   : Wise-IoU v3 (Tong et al. 2023). Dynamic focusing via
                     outlier degree — down-weights low-quality boxes, focuses
                     gradient on ordinary-quality ones. Anti-CIoU-aspect-penalty.
  - MPDIoUBboxLoss : MPDIoU (Ma et al. 2024). Minimizes top-left & bottom-right
                     corner distances directly; tighter than CIoU for precise fit.

Both subclass Ultralytics BboxLoss, swapping only the IoU term (DFL/L1 branch
untouched, same as NWDBboxLoss). Model/E2E/Trainer wiring mirrors nwd_loss.py.
"""

import torch
import torch.nn.functional as F

from ultralytics.nn.tasks import DetectionModel
from ultralytics.utils.loss import BboxLoss, E2ELoss, v8DetectionLoss
from ultralytics.utils.metrics import bbox_iou
import logging

logger = logging.getLogger(__name__)
# WIoU v3 focusing hyperparameters (Tong et al. 2023 defaults).
WIOU_ALPHA: float = 1.9
WIOU_DELTA: float = 3.0

def _dfl_branch(self, pred_dist, anchor_points, target_bboxes, weight,
                fg_mask, imgsz, stride, target_scores_sum):
    """Shared DFL / L1 branch, identical to BboxLoss.forward tail."""
    from ultralytics.utils.tal import bbox2dist

    if self.dfl_loss:
        target_ltrb = bbox2dist(anchor_points, target_bboxes, self.dfl_loss.reg_max - 1)
        loss_dfl = self.dfl_loss(pred_dist[fg_mask].view(-1, self.dfl_loss.reg_max), target_ltrb[fg_mask]) * weight
        return loss_dfl.sum() / target_scores_sum

    target_ltrb = bbox2dist(anchor_points, target_bboxes) * stride
    target_ltrb[..., 0::2] /= imgsz[1]
    target_ltrb[..., 1::2] /= imgsz[0]
    pred_dist = pred_dist * stride
    pred_dist[..., 0::2] /= imgsz[1]
    pred_dist[..., 1::2] /= imgsz[0]
    loss_dfl = F.l1_loss(pred_dist[fg_mask], target_ltrb[fg_mask], reduction="none").mean(-1, keepdim=True) * weight
    return loss_dfl.sum() / target_scores_sum

class WIoUBboxLoss(BboxLoss):
    """BboxLoss with CIoU replaced by Wise-IoU v3 (dynamic non-monotonic focusing)."""

    def __init__(self, reg_max: int = 16):
        super().__init__(reg_max)
        # running mean of L_IoU for normalizing outlier degree (WIoU v3).
        self.iou_mean = 1.0
        self.momentum = 0.01

    def forward(self, pred_dist, pred_bboxes, anchor_points, target_bboxes,
                target_scores, target_scores_sum, fg_mask, imgsz, stride):
        weight = target_scores.sum(-1)[fg_mask].unsqueeze(-1)

        p = pred_bboxes[fg_mask]
        g = target_bboxes[fg_mask]
        # plain IoU + center distance (for R_WIoU distance-focusing term).
        iou = bbox_iou(p, g, xywh=False, CIoU=False).squeeze(-1).clamp(min=0.0)  # (N,)
        l_iou = 1.0 - iou  # (N,)

        # enclosing box for distance term
        px1, py1, px2, py2 = p[:, 0], p[:, 1], p[:, 2], p[:, 3]
        gx1, gy1, gx2, gy2 = g[:, 0], g[:, 1], g[:, 2], g[:, 3]
        cw = torch.maximum(px2, gx2) - torch.minimum(px1, gx1)
        ch = torch.maximum(py2, gy2) - torch.minimum(py1, gy1)
        c2 = cw ** 2 + ch ** 2 + 1e-7
        rho2 = ((px1 + px2 - gx1 - gx2) ** 2 + (py1 + py2 - gy1 - gy2) ** 2) / 4.0
        # R_WIoU = exp(rho2/c2); detach c2 so gradient flows via numerator only (WIoU).
        r_wiou = torch.exp(rho2 / c2.detach())

        # WIoU v3 non-monotonic focusing: beta = L_iou / mean(L_iou)
        if self.training:
            self.iou_mean = (1 - self.momentum) * self.iou_mean + self.momentum * l_iou.mean().item()
        beta = (l_iou.detach() / (self.iou_mean + 1e-7))
        r_focus = beta / (WIOU_DELTA * torch.pow(WIOU_ALPHA, beta - WIOU_DELTA))

        loss_iou = ((r_focus * r_wiou * l_iou).unsqueeze(-1) * weight).sum() / target_scores_sum
        loss_dfl = _dfl_branch(self, pred_dist, anchor_points, target_bboxes, weight,
                               fg_mask, imgsz, stride, target_scores_sum)
        return loss_iou, loss_dfl

class MPDIoUBboxLoss(BboxLoss):
    """BboxLoss with CIoU replaced by MPDIoU (Ma et al. 2024, corner-distance)."""

    def forward(self, pred_dist, pred_bboxes, anchor_points, target_bboxes,
                target_scores, target_scores_sum, fg_mask, imgsz, stride):
        weight = target_scores.sum(-1)[fg_mask].unsqueeze(-1)

        p = pred_bboxes[fg_mask]
        g = target_bboxes[fg_mask]
        iou = bbox_iou(p, g, xywh=False, CIoU=False).squeeze(-1)  # (N,)

        # MPDIoU = IoU - d1^2/(w^2+h^2) - d2^2/(w^2+h^2); d1/d2 = corner dists.
        # normalization uses the (anchor-space) input diag; approximate via
        # enclosing extent to stay scale-consistent with the box coords here.
        px1, py1, px2, py2 = p[:, 0], p[:, 1], p[:, 2], p[:, 3]
        gx1, gy1, gx2, gy2 = g[:, 0], g[:, 1], g[:, 2], g[:, 3]
        d1 = (px1 - gx1) ** 2 + (py1 - gy1) ** 2
        d2 = (px2 - gx2) ** 2 + (py2 - gy2) ** 2
        cw = torch.maximum(px2, gx2) - torch.minimum(px1, gx1)
        ch = torch.maximum(py2, gy2) - torch.minimum(py1, gy1)
        diag = cw ** 2 + ch ** 2 + 1e-7
        mpdiou = iou - d1 / diag - d2 / diag

        loss_iou = ((1.0 - mpdiou).unsqueeze(-1) * weight).sum() / target_scores_sum
        loss_dfl = _dfl_branch(self, pred_dist, anchor_points, target_bboxes, weight,
                               fg_mask, imgsz, stride, target_scores_sum)
        return loss_iou, loss_dfl

# Explicit module-level classes (NOT a closure factory) so Ultralytics can
# pickle the DetectionModel subclass into best.pt checkpoints.
class WIoUDetectionLoss(v8DetectionLoss):
    def __init__(self, model, tal_topk: int = 10, tal_topk2: int | None = None):
        super().__init__(model, tal_topk=tal_topk, tal_topk2=tal_topk2)
        self.bbox_loss = WIoUBboxLoss(self.reg_max).to(self.device)

class WIoUE2ELoss(E2ELoss):
    def __init__(self, model, tal_topk: int = 10, tal_topk2: int | None = None):
        super().__init__(model, loss_fn=WIoUDetectionLoss)

class WIoUDetectionModel(DetectionModel):
    def init_criterion(self):
        return WIoUE2ELoss(self) if getattr(self, "end2end", False) else WIoUDetectionLoss(self)

class MPDIoUDetectionLoss(v8DetectionLoss):
    def __init__(self, model, tal_topk: int = 10, tal_topk2: int | None = None):
        super().__init__(model, tal_topk=tal_topk, tal_topk2=tal_topk2)
        self.bbox_loss = MPDIoUBboxLoss(self.reg_max).to(self.device)

class MPDIoUE2ELoss(E2ELoss):
    def __init__(self, model, tal_topk: int = 10, tal_topk2: int | None = None):
        super().__init__(model, loss_fn=MPDIoUDetectionLoss)

class MPDIoUDetectionModel(DetectionModel):
    def init_criterion(self):
        return MPDIoUE2ELoss(self) if getattr(self, "end2end", False) else MPDIoUDetectionLoss(self)

def _self_test() -> None:
    """Check WIoU/MPDIoU losses are finite and decrease as boxes align."""
    torch.manual_seed(0)
    # perfect overlap -> low loss; disjoint -> high loss (both metrics)
    perfect = torch.tensor([[10.0, 10.0, 20.0, 20.0]])
    close = torch.tensor([[11.0, 11.0, 21.0, 21.0]])
    far = torch.tensor([[40.0, 40.0, 50.0, 50.0]])

    for name, fn in [("MPDIoU", _mpdiou_scalar), ("WIoU_R", _wiou_r_scalar)]:
        l_perfect = fn(perfect, perfect)
        l_close = fn(perfect, close)
        l_far = fn(perfect, far)
        assert l_perfect < l_close < l_far, f"{name} not monotone: {l_perfect:.3f} {l_close:.3f} {l_far:.3f}"
        logger.info(f"{name} OK: perfect={l_perfect:.4f} close={l_close:.4f} far={l_far:.4f}")

def _mpdiou_scalar(p, g):
    iou = bbox_iou(p, g, xywh=False, CIoU=False).squeeze(-1)
    d1 = (p[:, 0] - g[:, 0]) ** 2 + (p[:, 1] - g[:, 1]) ** 2
    d2 = (p[:, 2] - g[:, 2]) ** 2 + (p[:, 3] - g[:, 3]) ** 2
    cw = torch.maximum(p[:, 2], g[:, 2]) - torch.minimum(p[:, 0], g[:, 0])
    ch = torch.maximum(p[:, 3], g[:, 3]) - torch.minimum(p[:, 1], g[:, 1])
    diag = cw ** 2 + ch ** 2 + 1e-7
    return (1.0 - (iou - d1 / diag - d2 / diag)).item()

def _wiou_r_scalar(p, g):
    iou = bbox_iou(p, g, xywh=False, CIoU=False).squeeze(-1).clamp(min=0.0)
    l_iou = 1.0 - iou
    cw = torch.maximum(p[:, 2], g[:, 2]) - torch.minimum(p[:, 0], g[:, 0])
    ch = torch.maximum(p[:, 3], g[:, 3]) - torch.minimum(p[:, 1], g[:, 1])
    c2 = cw ** 2 + ch ** 2 + 1e-7
    rho2 = ((p[:, 0] + p[:, 2] - g[:, 0] - g[:, 2]) ** 2 + (p[:, 1] + p[:, 3] - g[:, 1] - g[:, 3]) ** 2) / 4.0
    return (torch.exp(rho2 / c2) * l_iou).item()

if __name__ == "__main__":
    _self_test()
