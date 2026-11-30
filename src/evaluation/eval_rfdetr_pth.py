"""Evaluate RF-DETR .pth checkpoint (not .pt) using pycocotools.

Loads checkpoint, runs inference on val set, computes mAP@0.5:0.95 via COCOeval.

Usage:
    python eval_rfdetr_pth.py --coco-json PATH --img-dir PATH --weights PATH
    python eval_rfdetr_pth.py  # backward-compat defaults with DEPRECATION warning
"""
import argparse
import json
import sys
import torch
import numpy as np
from pathlib import Path
from PIL import Image
import yaml
import logging

logger = logging.getLogger(__name__)
PROJECT = Path(__file__).resolve().parent.parent.parent

# --- Legacy defaults (backward compat with positional sys.argv usage) ---
_LEGACY_COCO_JSON = PROJECT / "DsPCBSD+_coco_rfdetr" / "valid" / "_annotations.coco.json"
_LEGACY_IMG_DIR = PROJECT / "DsPCBSD+_coco_rfdetr" / "valid"
_LEGACY_CKPT = PROJECT / "results" / "runs" / "rfdetr" / "rfdetr_l_640_v11a_lrl" / "checkpoint_best_ema.pth"

def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Evaluate RF-DETR .pth checkpoint via COCOeval")
    p.add_argument("--coco-json", type=Path, default=None,
                   help="Path to COCO-format GT JSON")
    p.add_argument("--img-dir", type=Path, default=None,
                   help="Directory containing the validation images")
    p.add_argument("--weights", type=Path, default=None,
                   help="Path to .pth checkpoint")
    p.add_argument("--name", default="rfdetr_l_ep4_eval",
                   help="Run name for output directory")
    p.add_argument("--conf", type=float, default=0.001,
                   help="Confidence threshold")
    p.add_argument("--nms-iou", type=float, default=0.7,
                   help="NMS IoU threshold")
    p.add_argument("--batch", type=int, default=4,
                   help="Batch size (unused, kept for future)")
    return p

def _parse_args(argv=None):
    parser = _build_parser()
    args = parser.parse_args(argv)

    # Backward compat: if --coco-json not given, use legacy path with warning
    if args.coco_json is None:
        import warnings
        warnings.warn(
            "eval_rfdetr_pth.py: --coco-json / --img-dir not specified. "
            "Falling back to the bundled default layout DsPCBSD+_coco_rfdetr/valid/. "
            "Pass --coco-json and --img-dir explicitly. "
            "This fallback will be removed in a future version.",
            DeprecationWarning, stacklevel=2,
        )
        args.coco_json = _LEGACY_COCO_JSON
        args.img_dir = _LEGACY_IMG_DIR
    if args.weights is None:
        args.weights = _LEGACY_CKPT

    # Normalize paths
    args.coco_json = Path(args.coco_json).resolve()
    args.img_dir = Path(args.img_dir).resolve()
    args.weights = Path(args.weights).resolve()
    return args

def main(argv=None):
    args = _parse_args(argv)
    COCO_JSON = args.coco_json
    IMG_DIR = args.img_dir
    CKPT_PATH = args.weights
    NAME = args.name
    CONFIDENCE = args.conf
    NMS_IOU = args.nms_iou
    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

    logger.info(f"=== Evaluating {CKPT_PATH} ===")
    logger.info("Loading checkpoint...")
    ckpt = torch.load(CKPT_PATH, map_location=DEVICE, weights_only=False)
    state = ckpt.get("model", ckpt)
    ckpt_args = ckpt.get("args", {})
    logger.info(f"  Epoch: {ckpt.get('epoch', '?')}")
    logger.info(f"  Args lr: {ckpt_args.get('lr', '?')}")
    logger.info(f"  Args num_classes: {ckpt_args.get('num_select', 9)}")
    class_names = ckpt_args.get('class_names', [])
    logger.info(f"  Classes: {class_names}")

    # Build RF-DETR model from state dict
    logger.info("Building RF-DETR model from checkpoint via from_checkpoint...")

    # Use from_checkpoint API directly. Falls back to manual load if args missing.
    try:
        from rfdetr import RFDETRLarge
        model = RFDETRLarge.from_checkpoint(str(CKPT_PATH))
        logger.info(f"  Model loaded via from_checkpoint, class_names = {getattr(model, 'class_names', None)}")
    except KeyError as e:
        logger.info(f"  from_checkpoint failed: {e}")
        logger.info("  Loading checkpoint state_dict manually with PCB's 9 classes...")
        state = torch.load(str(CKPT_PATH), map_location="cpu", weights_only=False)
        state_dict = state.get("model", state.get("state_dict", state))
        num_classes = 9
        for arg_name in ["num_classes", "nc", "num_select"]:
            if arg_name in state:
                num_classes = state[arg_name]
                break
        logger.info(f"  Using num_classes={num_classes}")
        from rfdetr import RFDETRLarge
        model = RFDETRLarge(pretrain_weights=None, num_classes=num_classes)
        cleaned = {k.replace("module.", ""): v for k, v in state_dict.items()}
        missing, unexpected = model.model.load_state_dict(cleaned, strict=False)
        logger.info(f"  Loaded: {len(missing)} missing, {len(unexpected)} unexpected keys")

    # Load COCO GT
    logger.info(f"Loading COCO GT from {COCO_JSON}...")
    with open(COCO_JSON, encoding="utf-8") as f:
        gt = json.load(f)
    logger.info(f"  {len(gt['images'])} images, {len(gt['annotations'])} annotations")

    # Run inference
    logger.info(f"Running inference on {len(gt['images'])} images...")
    results = []
    with torch.no_grad():
        for i, img_info in enumerate(gt["images"]):
            if i % 100 == 0:
                logger.info(f"  {i}/{len(gt['images'])}")
            img_path = Path(img_info["file_name"])
            if not img_path.is_absolute():
                img_path = IMG_DIR / img_info["file_name"]
            if not img_path.exists():
                continue
            result = model.predict(str(img_path), confidence=CONFIDENCE, device=DEVICE)
            if result.is_empty():
                continue
            for j in range(len(result)):
                x1, y1, x2, y2 = result.xyxy[j].tolist()
                coco_cls = int(result.class_id[j]) + 1  # 0-based to 1-based
                score = float(result.confidence[j])
                w_box = x2 - x1
                h_box = y2 - y1
                results.append({
                    "image_id": img_info["id"],
                    "category_id": coco_cls,
                    "bbox": [x1, y1, w_box, h_box],
                    "score": score,
                })

    logger.info(f"  Got {len(results)} predictions")

    # Compute mAP via COCOeval
    logger.info("Computing mAP via COCOeval...")
    try:
        from pycocotools.coco import COCO
        from pycocotools.cocoeval import COCOeval
        import tempfile
        with tempfile.NamedTemporaryFile(mode='w', suffix='.json', delete=False, encoding='utf-8') as f:
            json.dump(results, f)
            pred_path = f.name
        with tempfile.NamedTemporaryFile(mode='w', suffix='.json', delete=False, encoding='utf-8') as f:
            json.dump(gt, f)
            gt_path = f.name
        coco_gt = COCO(gt_path)
        coco_dt = coco_gt.loadRes(pred_path)
        e = COCOeval(coco_gt, coco_dt, "bbox")
        e.evaluate()
        e.accumulate()
        e.summarize()
        s = e.stats
        logger.info()
        logger.info(f"=== Results for {NAME} ===")
        logger.info(f"  mAP@0.5:0.95 = {s[0]:.4f}")
        logger.info(f"  mAP@0.5 = {s[1]:.4f}")
        logger.info(f"  mAP@0.75 = {s[2]:.4f}")
        logger.info(f"  AP_small = {s[3]:.4f}")
        logger.info(f"  AP_medium = {s[4]:.4f}")
        logger.info(f"  AP_large = {s[5]:.4f}")
        logger.info(f"  AR@100 = {s[8]:.4f}")
        out_dir = PROJECT / "results" / "runs" / "rfdetr" / f"detect/{NAME}"
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "summary.json").write_text(json.dumps({
            "name": NAME,
            "mAP50_95": s[0], "mAP50": s[1], "MAPPING": s[2],
            "AP_small": s[3], "AP_medium": s[4], "AP_large": s[5],
            "AR1": s[6], "AR10": s[7], "AR100": s[8],
            "checkpoint": str(CKPT_PATH),
        }, indent=2), encoding="utf-8")
        logger.info(f"Saved: results/rfdetr/detect/{NAME}/summary.json")
    except Exception as e:
        logger.info(f"mAP compute failed: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()
