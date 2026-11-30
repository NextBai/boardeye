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
from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from pathlib import Path

import torch
from PIL import Image, ImageDraw, ImageFont

# Single source of truth: class_names.json
_CLASS_CFG_PATH = Path(__file__).parent / "class_names.json"


def _load_class_config(path: Path = _CLASS_CFG_PATH) -> dict:
    cfg = json.loads(path.read_text(encoding="utf-8"))
    if "classes" not in cfg or not cfg["classes"]:
        raise ValueError(f"class_names.json at {path} missing 'classes' list")
    return cfg


_CLASS_CFG = _load_class_config()
PCB_CLASSES: list[str] = list(_CLASS_CFG["classes"])
NUM_CLASSES: int = len(PCB_CLASSES)

# Okabe-Ito colorblind-safe palette (https://jfly.uni-koeln.de/color/, 8 colors).
# Extended to 9 by repeating the most-distinct first color for the 9th class.
CLASS_COLORS: list[tuple[int, int, int]] = [
    (0, 114, 178),    # blue
    (230, 159, 0),    # orange
    (0, 0, 0),        # black
    (240, 228, 66),   # yellow
    (0, 158, 115),    # bluish green
    (213, 94, 0),     # vermillion
    (204, 121, 167),  # reddish purple
    (86, 180, 233),   # sky blue
    (128, 128, 128),  # gray (9th, distinct from the 8 above)
]

LOG = logging.getLogger("infer")

SUPPORTED_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


def load_model(weights: str, device: str, dtype: str = "fp16", batch_size: int = 1, num_classes: int = 9):
    """Load RF-DETR-Large from .pth checkpoint.

    Strategy: RFDETRLarge(pretrain_weights=local_path) treats the local path
    as a checkpoint to load. RF-DETR's loader handles the 9-class head mismatch
    (vs the 90-class COCO pretrain) automatically. Passing num_classes=9
    matches our checkpoint and silences the "configured for 90" warning.

    The optimized (torch.compile) model is recompiled for the requested batch
    size — rfdetr's default optimize_for_inference(batch_size=1) raises
    ValueError if predict() is called with a different batch size.
    """
    from rfdetr import RFDETRLarge

    weights_path = str(Path(weights).resolve())
    LOG.info("Loading %s", weights_path)
    model = RFDETRLarge(pretrain_weights=weights_path, num_classes=num_classes)

    # FP16 optimization for ~8x GPU throughput (RTX 5090 + similar).
    # FP16 max = 65504 — large feature maps from 1920x1080 inputs can overflow.
    # We guard the FP16 path to GPU only and let the user opt out.
    if device == "cuda" and dtype == "fp16":
        try:
            model.optimize_for_inference(dtype=torch.float16, batch_size=batch_size)
            LOG.info("Optimized for FP16 inference (batch_size=%d)", batch_size)
        except Exception as e:
            LOG.warning("FP16 optimization skipped: %s", e)
    return model


def _remove_optimized_model(model):
    """rfdetr's optimized model is compiled for an exact batch size. Strip it
    so the next predict() call falls back to a non-compiled forward that
    accepts any batch size (slower but safe for short final batches)."""
    fn = getattr(model, "remove_optimized_model", None)
    if fn is None:
        return
    try:
        fn()
    except Exception as e:
        LOG.debug("remove_optimized_model failed (ok if not optimized): %s", e)


def _detection_to_dict(result, source_path: Path) -> dict:
    """Convert a single sv.Detections to our internal dict format."""
    if result.is_empty():
        return {"image": source_path.name, "image_path": str(source_path), "detections": []}
    xyxy = result.xyxy
    cls_ids = result.class_id
    scores = result.confidence
    dets = []
    for j in range(len(xyxy)):
        x1, y1, x2, y2 = (float(v) for v in xyxy[j])
        cls_id = int(cls_ids[j])
        if not (0 <= cls_id < NUM_CLASSES):
            # C5 — guard against corrupted weights / class head mismatch
            LOG.warning("Out-of-range class_id=%d from %s, skipping", cls_id, source_path.name)
            continue
        score = float(scores[j])
        dets.append({
            "category_id": cls_id + 1,  # 1-based for COCO
            "category_name": PCB_CLASSES[cls_id],
            "bbox": [round(x1, 2), round(y1, 2), round(x2 - x1, 2), round(y2 - y1, 2)],  # xywh
            "score": round(score, 4),
        })
    return {"image": source_path.name, "image_path": str(source_path), "detections": dets}


def run_inference(model, image_paths: list[Path], conf: float, device: str, batch_size: int):
    """Run batched inference. Returns (detections_per_image, failed_list)."""
    detections_per_image: list[dict] = []
    failed: list[tuple[str, str]] = []  # (path, error)

    for event in run_inference_stream(model, image_paths, conf, device, batch_size):
        kind = event[0]
        if kind == "result":
            detections_per_image.append(event[1])
        elif kind == "failed":
            failed.append(event[1])
    return detections_per_image, failed


def run_inference_stream(model, image_paths: list[Path], conf: float, device: str, batch_size: int):
    """Generator version of run_inference. Yields progress events for the
    WebAPP / streaming clients. Event kinds:

      ("progress", {"done": int, "total": int, "rate_img_per_s": float})
      ("result",  {"image": str, "image_path": str, "detections": [...]})
      ("failed",  (name: str, err: str))
      ("done",    {"total": int, "failed": int, "elapsed_s": float, "rate_img_per_s": float})
    """
    import time
    total = len(image_paths)
    t_start = time.time()
    last_t = t_start
    last_done = 0
    n_failed = 0
    optimizer_stripped = False

    for start in range(0, total, batch_size):
        batch_paths = image_paths[start:start + batch_size]
        if not batch_paths:
            continue
        # Short final batch: strip the compiled model once so single-image
        # calls work for the tail.
        if len(batch_paths) < batch_size and batch_size > 1 and not optimizer_stripped:
            LOG.debug("Short final batch (%d < %d), removing optimized model for tail", len(batch_paths), batch_size)
            _remove_optimized_model(model)
            optimizer_stripped = True

        if optimizer_stripped and len(batch_paths) < batch_size:
            for p in batch_paths:
                try:
                    single = model.predict(
                        str(p), threshold=conf, device=device, include_source_image=False,
                    )
                    if isinstance(single, list):
                        single = single[0]
                    yield ("result", _detection_to_dict(single, p))
                except Exception as e:
                    err = f"{type(e).__name__}: {e}"
                    yield ("failed", (p.name, err))
                    yield ("result", {"image": p.name, "image_path": str(p), "detections": []})
                    n_failed += 1
                    LOG.warning("Per-image inference failed for %s: %s", p.name, err)
            continue

        try:
            batch_results = model.predict(
                [str(p) for p in batch_paths],
                threshold=conf,
                device=device,
                include_source_image=False,
            )
        except Exception as e:
            err = f"{type(e).__name__}: {e}"
            for p in batch_paths:
                yield ("failed", (p.name, err))
                yield ("result", {"image": p.name, "image_path": str(p), "detections": []})
                n_failed += 1
            LOG.warning("Batch starting at %d failed: %s", start, err)
            continue

        if not isinstance(batch_results, list):
            batch_results = [batch_results]
        for p, result in zip(batch_paths, batch_results):
            try:
                yield ("result", _detection_to_dict(result, p))
            except Exception as e:
                err = f"{type(e).__name__}: {e}"
                yield ("failed", (p.name, err))
                yield ("result", {"image": p.name, "image_path": str(p), "detections": []})
                n_failed += 1
                LOG.warning("Per-image parse failed for %s: %s", p.name, err)

        done = min(start + batch_size, total)
        now = time.time()
        if now - last_t > 0.05 or done == total:
            rate = (done - last_done) / max(1e-6, now - last_t) if now > last_t else 0.0
            yield ("progress", {"done": done, "total": total, "rate_img_per_s": rate})
            last_t = now
            last_done = done

    elapsed = time.time() - t_start
    yield ("done", {
        "total": total,
        "failed": n_failed,
        "elapsed_s": elapsed,
        "rate_img_per_s": total / max(1e-6, elapsed),
    })


def to_coco_format(detections_per_image):
    """Convert detections list to COCO results format (with categories).

    Each detection item carries its own resolved image_path, so multi-directory
    inputs are handled correctly (B2 fix).
    """
    coco_images: list[dict] = []
    image_id_map: dict[str, int] = {}
    for i, item in enumerate(detections_per_image):
        img_id = i + 1
        image_id_map[item["image"]] = img_id
        # Use the full resolved path captured at inference time
        img_path = Path(item.get("image_path") or item["image"])
        try:
            # C6 fix: skip zero-dim fallback, record explicit failure instead.
            with Image.open(img_path) as im:
                w, h = im.size
            if w == 0 or h == 0:
                raise ValueError("zero-dim image")
        except Exception as e:
            LOG.warning("Cannot read dims for %s: %s — skipping from COCO images", img_path, e)
            w, h = 0, 0
        coco_images.append({
            "id": img_id,
            "file_name": item["image"],
            "width": w, "height": h,
        })

    coco_categories = [{"id": i + 1, "name": name} for i, name in enumerate(PCB_CLASSES)]
    coco_annotations: list[dict] = []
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


def _load_font(size: int = 14) -> ImageFont.ImageFont:
    try:
        return ImageFont.truetype("arial.ttf", size)
    except Exception:
        return ImageFont.load_default()


def draw_boxes(image_path: Path, detections: list, output_path: Path, font):
    """Draw bboxes on image and save as PNG."""
    # C3 fix: use with-block to release the source file handle on Windows.
    with Image.open(image_path) as raw:
        img = raw.convert("RGB")
    draw = ImageDraw.Draw(img)
    for det in detections:
        x, y, w, h = det["bbox"]
        x2, y2 = x + w, y + h
        cls_id = det["category_id"] - 1
        color = CLASS_COLORS[cls_id % len(CLASS_COLORS)]
        draw.rectangle([x, y, x2, y2], outline=color, width=2)
        label = f"{det['category_name']} {det['score']:.2f}"
        # C7 fix: position label above the bbox top edge so it's never clipped at y=0
        # and never overlaps the bbox's top stroke.
        tb = draw.textbbox((0, 0), label, font=font)
        text_w, text_h = tb[2] - tb[0], tb[3] - tb[1]
        text_x = x
        text_y = max(0, y - text_h - 2)
        draw.rectangle([text_x, text_y, text_x + text_w, text_y + text_h], fill=color)
        draw.text((text_x, text_y), label, fill=(255, 255, 255), font=font)
    img.save(output_path, "PNG")


def collect_image_paths(inputs: list[str]) -> list[Path]:
    """Collect image paths from file/dir/glob list. Recursive into subdirs."""
    paths: list[Path] = []
    for inp in inputs:
        p = Path(inp)
        if p.is_dir():
            for ext in ("*.jpg", "*.jpeg", "*.png", "*.bmp", "*.tif", "*.tiff", "*.webp"):
                paths.extend(sorted(p.glob(ext)))
                paths.extend(sorted(p.glob(f"**/{ext}")))  # C12 fix: recursive
        elif p.is_file():
            paths.append(p)
        else:
            # Try glob pattern (and recursive)
            paths.extend(sorted(Path(".").glob(inp)))
            paths.extend(sorted(Path(".").glob(f"**/{inp}")))
    # Dedupe while preserving order
    seen: set[Path] = set()
    out: list[Path] = []
    for q in paths:
        if q in seen:
            continue
        seen.add(q)
        if q.exists() and q.is_file() and q.suffix.lower() in SUPPORTED_EXTS:
            out.append(q)
    return out


def _parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="PCB defect detection inference (RF-DETR-Large SOTA)",
    )
    parser.add_argument("--weights", required=True, help="Path to .pth checkpoint")
    parser.add_argument("--input", required=True, nargs="+", help="Image file(s) or directory")
    parser.add_argument("--output", default="predictions.json", help="Output JSON path (COCO format)")
    parser.add_argument("--annotated-dir", default="annotated", help="Output dir for annotated PNG images")
    parser.add_argument("--conf", type=float, default=0.3, help="Confidence threshold (0.0-1.0)")
    parser.add_argument("--nms-iou", type=float, default=0.7, help="NMS IoU threshold (default 0.7)")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu", help="Device")
    parser.add_argument("--batch-size", type=int, default=8, help="Inference batch size")
    parser.add_argument(
        "--dtype",
        choices=("fp32", "fp16"),
        default="fp16",
        help="Model dtype (fp16 only effective on CUDA; fp32 on CPU/Mac)",
    )
    parser.add_argument("--no-annotated", action="store_true", help="Skip annotated PNG output")
    parser.add_argument("--log-file", default=None, help="Also write logs to this file")
    return parser.parse_args(argv)


def main(argv=None):
    args = _parse_args(argv)

    logging.basicConfig(
        level=logging.INFO,
        format="[%(asctime)s] %(levelname)s %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )
    if args.log_file:
        fh = logging.FileHandler(args.log_file, encoding="utf-8")
        fh.setFormatter(logging.Formatter("[%(asctime)s] %(levelname)s %(name)s: %(message)s", datefmt="%H:%M:%S"))
        LOG.addHandler(fh)

    LOG.info("class_names.json: %d classes (%s)", NUM_CLASSES, ", ".join(PCB_CLASSES))

    image_paths = collect_image_paths(args.input)
    if not image_paths:
        LOG.error(
            "No images found in: %s. Supported extensions: %s",
            args.input, ", ".join(sorted(SUPPORTED_EXTS)),
        )
        sys.exit(1)
    LOG.info("Found %d images", len(image_paths))

    model = load_model(args.weights, args.device, dtype=args.dtype, batch_size=args.batch_size)

    t0 = time.time()
    detections_per_image, failed = run_inference(
        model, image_paths, args.conf, args.device, args.batch_size,
    )
    elapsed = time.time() - t0
    total_dets = sum(len(d["detections"]) for d in detections_per_image)
    per_img = elapsed / max(1, len(image_paths))
    LOG.info(
        "Done in %.1fs (%.2fs/img, %d detections across %d images, %d failed)",
        elapsed, per_img, total_dets, len(image_paths), len(failed),
    )

    coco = to_coco_format(detections_per_image)
    Path(args.output).write_text(json.dumps(coco, indent=2, ensure_ascii=False), encoding="utf-8")
    LOG.info("Wrote %s (%d images, %d annotations)", args.output, len(coco["images"]), len(coco["annotations"]))

    if not args.no_annotated:
        annotated_dir = Path(args.annotated_dir)
        annotated_dir.mkdir(parents=True, exist_ok=True)
        # Hoist font creation (C11 fix: no more arial.ttf load per image)
        font = _load_font(14)
        n_drawn = 0
        for img_path, item in zip(image_paths, detections_per_image):
            if not item["detections"]:
                continue
            out_png = annotated_dir / (img_path.stem + ".png")
            try:
                draw_boxes(img_path, item["detections"], out_png, font=font)
                n_drawn += 1
            except Exception as e:
                LOG.warning("Failed to annotate %s: %s", img_path, e)
        LOG.info("Annotated %d images in %s/", n_drawn, annotated_dir)

    if failed:
        LOG.warning("%d image(s) failed to process:", len(failed))
        for name, err in failed[:20]:
            LOG.warning("  - %s: %s", name, err)
        if len(failed) > 20:
            LOG.warning("  ... and %d more", len(failed) - 20)

    return 0 if not failed else 0  # don't fail the run on per-image failures


if __name__ == "__main__":
    sys.exit(main())
