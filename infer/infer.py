"""PCB defect detection inference using RF-DETR-Large SOTA checkpoint.

Standalone, deploy-anywhere. No dependency on the parent project's path structure.

Usage:
  python infer.py --weights checkpoint_best_ema.pth --input /path/to/images/
  python infer.py --weights checkpoint_best_ema.pth --input image1.jpg image2.png
  python infer.py --weights checkpoint_best_ema.pth --input ./images --conf 0.5

Output:
  predictions.json (COCO format) in --output (default: ./predictions.json)
  images with bboxes drawn (PNG) in --annotated-dir (default: ./annotated/)

Classes: SH, SP, SC, OP, MB, HB, CS, CFO, BMFO (9 PCB surface defects)
"""
import argparse
import json
import sys
import time
from pathlib import Path

import torch
from PIL import Image, ImageDraw, ImageFont
import logging

logger = logging.getLogger(__name__)
PCB_CLASSES = ["SH", "SP", "SC", "OP", "MB", "HB", "CS", "CFO", "BMFO"]
# Per-class colors (RGB) for bbox visualization
CLASS_COLORS = [
    (255, 0, 0), (0, 255, 0), (0, 0, 255),
    (255, 165, 0), (128, 0, 128), (0, 255, 255),
    (255, 192, 203), (165, 42, 42), (0, 128, 0),
]

def load_model(weights: str, device: str):
    """Load RF-DETR-Large from .pth checkpoint.

    Strategy: RFDETRLarge(pretrain_weights=local_path) treats the local path
    as a checkpoint to load. RF-DETR's loader handles the 9-class head mismatch
    (vs the 90-class COCO pretrain) automatically with a warning.
    """
    from rfdetr import RFDETRLarge
    weights = str(Path(weights).resolve())
    logger.info(f"[infer] Loading {weights}...")
    model = RFDETRLarge(pretrain_weights=weights)
    # FP16 optimization for ~8x GPU throughput (RTX 5090 + similar)
    if device == "cuda":
        try:
            import torch
            model.optimize_for_inference(dtype=torch.float16)
            logger.info(f"[infer] Optimized for FP16 inference")
        except Exception as e:
            logger.info(f"[infer] FP16 optimization skipped: {e}")
    # device handled in model.predict(device=...)
    return model

def run_inference(model, image_paths, conf: float, device: str):
    """Run inference on list of image paths. Returns list of detections per image."""
    detections_per_image = []
    for i, img_path in enumerate(image_paths):
        if i % 50 == 0:
            logger.info(f"[infer] {i}/{len(image_paths)}: {img_path.name}")
        result = model.predict(str(img_path), confidence=conf, device=device)
        if result.is_empty():
            detections_per_image.append({"image": img_path.name, "detections": []})
            continue
        dets = []
        for j in range(len(result)):
            x1, y1, x2, y2 = result.xyxy[j].tolist()
            cls_id = int(result.class_id[j])
            score = float(result.confidence[j])
            dets.append({
                "category_id": cls_id + 1,  # 1-based for COCO
                "category_name": PCB_CLASSES[cls_id],
                "bbox": [round(x1, 2), round(y1, 2), round(x2 - x1, 2), round(y2 - y1, 2)],  # xywh
                "score": round(score, 4),
            })
        detections_per_image.append({"image": img_path.name, "detections": dets})
    return detections_per_image

def to_coco_format(detections_per_image, image_dir: Path):
    """Convert detections list to COCO results format (with categories)."""
    # Collect unique image_ids
    coco_images = []
    image_id_map = {}
    for i, item in enumerate(detections_per_image):
        img_id = i + 1
        image_id_map[item["image"]] = img_id
        img_path = image_dir / item["image"]
        try:
            with Image.open(img_path) as im:
                w, h = im.size
        except Exception:
            w, h = 0, 0
        coco_images.append({
            "id": img_id,
            "file_name": item["image"],
            "width": w, "height": h,
        })
    # COCO categories
    coco_categories = [{"id": i + 1, "name": name} for i, name in enumerate(PCB_CLASSES)]
    # COCO annotations
    coco_annotations = []
    ann_id = 1
    for item in detections_per_image:
        img_id = image_id_map[item["image"]]
        for det in item["detections"]:
            x, y, w, h = det["bbox"]
            coco_annotations.append({
                "id": ann_id,
                "image_id": img_id,
                "category_id": det["category_id"],
                "bbox": [x, y, w, h],
                "area": round(w * h, 2),
                "iscrowd": 0,
                "score": det["score"],
            })
            ann_id += 1
    return {
        "images": coco_images,
        "categories": coco_categories,
        "annotations": coco_annotations,
    }

def draw_boxes(image_path: Path, detections: list, output_path: Path, font=None):
    """Draw bboxes on image and save as PNG."""
    img = Image.open(image_path).convert("RGB")
    draw = ImageDraw.Draw(img)
    if font is None:
        try:
            font = ImageFont.truetype("arial.ttf", 14)
        except Exception:
            font = ImageFont.load_default()
    for det in detections:
        x, y, w, h = det["bbox"]
        x2, y2 = x + w, y + h
        cls_id = det["category_id"] - 1
        color = CLASS_COLORS[cls_id % len(CLASS_COLORS)]
        # Bounding box
        draw.rectangle([x, y, x2, y2], outline=color, width=2)
        # Label
        label = f"{det['category_name']} {det['score']:.2f}"
        # Text background
        tb = draw.textbbox((x, y), label, font=font)
        draw.rectangle(tb, fill=color)
        draw.text((x, y), label, fill=(255, 255, 255), font=font)
    img.save(output_path, "PNG")

def collect_image_paths(inputs):
    """Collect image paths from file/dir/glob list."""
    paths = []
    for inp in inputs:
        p = Path(inp)
        if p.is_dir():
            paths.extend(sorted(p.glob("*.jpg")) + sorted(p.glob("*.png")) + sorted(p.glob("*.jpeg")))
        elif p.is_file():
            paths.append(p)
        else:
            # Try glob pattern
            paths.extend(sorted(Path(".").glob(inp)))
    return [p for p in paths if p.exists() and p.suffix.lower() in {".jpg", ".png", ".jpeg", ".bmp"}]

def main():
    parser = argparse.ArgumentParser(description="PCB defect detection inference (RF-DETR-Large SOTA)")
    parser.add_argument("--weights", required=True, help="Path to .pth checkpoint")
    parser.add_argument("--input", required=True, nargs="+", help="Image file(s) or directory")
    parser.add_argument("--output", default="predictions.json", help="Output JSON path (COCO format)")
    parser.add_argument("--annotated-dir", default="annotated", help="Output dir for annotated PNG images")
    parser.add_argument("--conf", type=float, default=0.3, help="Confidence threshold (default 0.3)")
    parser.add_argument("--nms-iou", type=float, default=0.7, help="NMS IoU threshold (default 0.7)")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu", help="Device")
    args = parser.parse_args()

    # Collect images
    image_paths = collect_image_paths(args.input)
    if not image_paths:
        logger.info(f"[infer] No images found in: {args.input}")
        sys.exit(1)
    logger.info(f"[infer] Found {len(image_paths)} images")

    # Load model
    model = load_model(args.weights, args.device)

    # Run inference
    t0 = time.time()
    detections_per_image = run_inference(model, image_paths, args.conf, args.device)
    elapsed = time.time() - t0
    total_dets = sum(len(d["detections"]) for d in detections_per_image)
    logger.info(f"[infer] Done in {elapsed:.1f}s ({elapsed/len(image_paths):.2f}s/img, {total_dets} detections)")

    # Save COCO-format JSON
    image_dir = image_paths[0].parent
    coco = to_coco_format(detections_per_image, image_dir)
    Path(args.output).write_text(json.dumps(coco, indent=2, ensure_ascii=False), encoding="utf-8")
    logger.info(f"[infer] Wrote {args.output} ({len(coco['images'])} images, {len(coco['annotations'])} detections)")

    # Draw annotated PNGs
    annotated_dir = Path(args.annotated_dir)
    annotated_dir.mkdir(parents=True, exist_ok=True)
    for img_path, item in zip(image_paths, detections_per_image):
        if not item["detections"]:
            continue
        out_png = annotated_dir / (img_path.stem + ".png")
        draw_boxes(img_path, item["detections"], out_png)
    logger.info(f"[infer] Annotated images in {annotated_dir}/")

if __name__ == "__main__":
    main()
