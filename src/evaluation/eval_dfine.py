"""D-FINE COCO-format evaluator (2026-07-29).

D-FINE outputs are different from YOLO — uses DETR-style bipartite matching.
This script converts predictions to COCO JSON format and runs pycocotools
mAP, which is what D-FINE authors report in their paper.

Also supports single-checkpoint mAP (no ensemble) for tracking training progress.

Usage:
  python scripts/eval_dfine.py --weights runs/detect/dfine_s_pcb_v1/best.pt \\
      --data DsPCBSD+_aug/.resolved.yaml --name dfine_v1_eval
"""

import argparse
import json
import sys
import time
from pathlib import Path

import torch
from PIL import Image
import logging

logger = logging.getLogger(__name__)
ROOT = Path(__file__).resolve().parent.parent.parent

PCB_CLASSES = ["SH", "SP", "SC", "OP", "MB", "HB", "CS", "CFO", "BMFO"]

def load_gt_coco(dataset_yaml: str):
    """Return COCO-format dict for the original val set."""
    import yaml
    with open(dataset_yaml, encoding="utf-8") as f:
        data = yaml.safe_load(f)
    val_dir = Path(data["val"])
    candidate_dirs = [
        val_dir.parent.parent / "labels" / val_dir.name,
        val_dir.parent / "labels" / val_dir.name,
        val_dir.parent / "labels",
    ]
    label_dir = next((d for d in candidate_dirs if d.exists()), None)
    img_files = sorted(val_dir.glob("*.jpg")) + sorted(val_dir.glob("*.png"))

    images, annotations = [], []
    for img_id, img_path in enumerate(img_files):
        with Image.open(img_path) as im:
            iw, ih = im.size
        images.append({"id": img_id, "file_name": img_path.name,
                       "width": iw, "height": ih})
        lab = label_dir / f"{img_path.stem}.txt"
        if not lab.exists():
            continue
        for line in lab.read_text(encoding="utf-8", errors="replace").strip().splitlines():
            if not line.strip():
                continue
            parts = line.split()
            cls = int(parts[0])
            cx, cy, w, h = map(float, parts[1:5])
            x1 = (cx - w / 2) * iw
            y1 = (cy - h / 2) * ih
            bw = w * iw
            bh = h * ih
            annotations.append({
                "id": len(annotations), "image_id": img_id,
                "category_id": cls, "bbox": [x1, y1, bw, bh],
                "area": bw * bh, "iscrowd": 0,
            })
    categories = [{"id": i, "name": n} for i, n in enumerate(PCB_CLASSES)]
    return {"images": images, "annotations": annotations, "categories": categories}, [str(p) for p in img_files]

@torch.no_grad()
def run_inference(model, processor, img_paths, device, batch_size=8, conf=0.001):
    """Run D-FINE inference, return COCO-format predictions list."""
    preds = []
    n = len(img_paths)
    t0 = time.time()
    for i in range(0, n, batch_size):
        chunk = img_paths[i:i + batch_size]
        imgs = [Image.open(p).convert("RGB") for p in chunk]
        inputs = processor(images=imgs, return_tensors="pt").to(device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            outputs = model(**inputs)
        # Post-process: list of dicts per image with boxes, scores, labels
        target_sizes = torch.tensor([Image.open(p).size[::-1] for p in chunk], device=device)
        results = processor.post_process_object_detection(outputs, target_sizes=target_sizes, threshold=conf)
        for img_idx, (img_path, res) in enumerate(zip(chunk, results)):
            img_id = i + img_idx
            boxes = res["boxes"].float().cpu().numpy()
            scores = res["scores"].float().cpu().numpy()
            labels = res["labels"].cpu().numpy().astype(int)
            for box, score, lbl in zip(boxes, scores, labels):
                x1, y1, x2, y2 = box.tolist()
                preds.append({
                    "image_id": img_id, "category_id": int(lbl),
                    "bbox": [x1, y1, x2 - x1, y2 - y1],  # COCO xywh
                    "score": float(score),
                })
        elapsed = time.time() - t0
        done = min(i + batch_size, n)
        eta = elapsed / done * (n - done) if done else 0
        logger.info(f"  [infer] {done}/{n}  elapsed={elapsed:.1f}s  ETA={eta:.1f}s")
    return preds

def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--weights", required=True, help="path to D-FINE checkpoint")
    p.add_argument("--data", default=str(ROOT / "DsPCBSD+_aug" / ".resolved.yaml"))
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--conf", type=float, default=0.001)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--name", required=True)
    args = p.parse_args()

    from transformers import AutoImageProcessor, DFineForObjectDetection

    logger.info(f"[setup] loading {args.weights}")
    device = "cuda"
    processor = AutoImageProcessor.from_pretrained("ustc-community/dfine-small-coco")
    processor.size = {"height": args.imgsz, "width": args.imgsz}
    model = DFineForObjectDetection.from_pretrained(
        "ustc-community/dfine-small-coco", num_labels=9, ignore_mismatched_sizes=True,
    )
    # Load fine-tuned weights
    ckpt = torch.load(args.weights, map_location="cpu", weights_only=False)
    sd = ckpt.get("model_state_dict", ckpt)
    miss, unexp = model.load_state_dict(sd, strict=False)
    logger.info(f"[setup] loaded with missing={len(miss)} unexpected={len(unexp)}")
    model.to(device).eval()

    logger.info("[gt] building COCO GT ...")
    coco_gt, img_paths = load_gt_coco(args.data)
    logger.info(f"[gt] {len(coco_gt['images'])} imgs, {len(coco_gt['annotations'])} boxes")

    logger.info("[infer] running inference ...")
    preds = run_inference(model, processor, img_paths, device, args.batch, args.conf)
    logger.info(f"[infer] {len(preds)} predictions")

    try:
        from pycocotools.coco import COCO
        from pycocotools.cocoeval import COCOeval
    except ImportError:
        logger.info("[err] pycocotools not installed. pip install pycocotools-windows for Windows.")
        sys.exit(1)
    import tempfile
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False, encoding="utf-8") as f:
        json.dump(coco_gt, f)
        gt_path = f.name
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False, encoding="utf-8") as f:
        json.dump(preds, f)
        pred_path = f.name

    coco_gt_obj = COCO(gt_path)
    coco_pred_obj = coco_gt_obj.loadRes(pred_path)
    coco_eval = COCOeval(coco_gt_obj, coco_pred_obj, "bbox")
    coco_eval.evaluate()
    coco_eval.accumulate()
    coco_eval.summarize()

    # Extract metrics
    stats = coco_eval.stats  # [AP, AP50, AP75, APs, APm, APl, AR1, AR10, AR100, ARs, ARm, ARl]
    out = {
        "name": args.name, "weights": args.weights, "n_imgs": len(coco_gt["images"]),
        "n_preds": len(preds),
        "mAP50_95": float(stats[0]), "mAP50": float(stats[1]), "mAP75": float(stats[2]),
        "AP_small": float(stats[3]), "AP_medium": float(stats[4]), "AP_large": float(stats[5]),
        "AR1": float(stats[6]), "AR10": float(stats[7]), "AR100": float(stats[8]),
        "baseline_mAP50_95_for_ref": 0.4896,
    }
    out_dir = Path(f"runs/detect/{args.name}")
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "summary.json").write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    logger.info("=" * 60)
    logger.info(f"  mAP50-95 = {out['mAP50_95']:.4f}   (YOLO26x baseline=0.4896)")
    logger.info(f"  mAP50    = {out['mAP50']:.4f}")
    logger.info(f"  mAP75    = {out['mAP75']:.4f}")
    logger.info(f"  AP_small={out['AP_small']:.4f}  AP_medium={out['AP_medium']:.4f}  AP_large={out['AP_large']:.4f}")
    logger.info(f"  delta vs YOLO26x: {out['mAP50_95'] - 0.4896:+.4f}")
    logger.info(f"  summary -> {out_dir / 'summary.json'}")
    logger.info("=" * 60)

if __name__ == "__main__":
    main()
