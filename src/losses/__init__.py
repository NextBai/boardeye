"""Training-time custom losses and DetectionModel subclasses for YOLO26x PCB detection.

Modules:
    iou_losses  - WIoU v3 / MPDIoU box losses (ablation, kept for reproducibility)
    supcon_head - Supervised contrastive projection head + loss
    nwd_loss    - NWD / NWD-IoU box losses, SupCon mixin, DetectionModel registry
"""
