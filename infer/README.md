# PCB Detect — RF-DETR-Large Inference (Deploy Anywhere)

Standalone inference package for the SOTA PCB defect detector. Trained on DsPCBSD+ (9-class, 226×226 PCB surface defects), achieves **mAP@0.5:0.95 = 0.5411 EMA** (+10.5% over YOLO26x baseline).

## Contents

```
infer/
├── README.md                  # This file
├── infer.py                   # Main inference script (CLI)
├── class_names.json           # Class labels + metadata
├── requirements.txt           # Python dependencies
├── checkpoint_best_ema.pth    # SOTA weights (134 MB, v11a ep9, EMA 0.5411)
└── (predictions.json, annotated/) # Created on first run
```

## Quick start

```bash
# 1. Install dependencies (one-time)
pip install -r requirements.txt

# 2. Run inference on a directory of images
python infer.py --weights checkpoint_best_ema.pth --input /path/to/images/

# 3. Run on individual images
python infer.py --weights checkpoint_best_ema.pth --input img1.jpg img2.png

# 4. Adjust confidence threshold
python infer.py --weights checkpoint_best_ema.pth --input ./test/ --conf 0.5
```

## Output

For each run, two artifacts are produced:

| Path | Format | Content |
|---|---|---|
| `predictions.json` | COCO results | `images[]`, `categories[]`, `annotations[]` (with `score`, `bbox` in xywh) |
| `annotated/*.png` | PNG with bboxes | Each image with colored bboxes and class labels (filtered to conf ≥ threshold) |

## CLI options

| Flag | Default | Description |
|---|---|---|
| `--weights` | (required) | Path to `.pth` checkpoint |
| `--input` | (required) | One or more image files or directories (recursively globs `*.jpg`, `*.png`, `*.jpeg`, `*.bmp`) |
| `--output` | `predictions.json` | Output JSON path (COCO format) |
| `--annotated-dir` | `annotated/` | Output directory for annotated PNGs |
| `--conf` | `0.3` | Confidence threshold (0.0–1.0) |
| `--device` | `cuda` if available else `cpu` | Inference device |

## Classes (9 PCB surface defects)

| ID | Name | Description |
|---|---|---|
| 1 | SH | Solder hole |
| 2 | SP | Spurious copper |
| 3 | SC | Short circuit |
| 4 | OP | Open circuit |
| 5 | MB | Mouse bite |
| 6 | HB | Hole breakout |
| 7 | CS | Copper splash |
| 8 | CFO | Conducting filament |
| 9 | BMFO | Burnt mark / fake open |

## Performance (SOTA metrics on DsPCBSD+ val set)

| Metric | Value |
|---|---|
| mAP@0.5:0.95 (EMA) | **0.5411** |
| mAP@0.5 | 0.8478 |
| mAP@0.75 | 0.5353 |
| vs YOLO26x baseline (0.4896) | **+0.0515 absolute / +10.5% relative** |

## Hardware

- **Trained on**: NVIDIA RTX 5090 (32 GB, Blackwell SM 120), Windows 11
- **Inference**: Works on any CUDA-capable GPU (≥ 6 GB VRAM recommended) or CPU (slower)

## Reproducing SOTA

If you want to retrain instead of just deploying, see the parent project's `README.md` and reproduce the v8 → v9 → v11a three-run recipe.

## Limitations

- Trained on 226×256 PCB images. For very different resolutions or domains, fine-tune from `checkpoint_best_ema.pth` rather than using out-of-the-box.
- Single-class model (9 PCB defects). For other defect types, collect labeled data and fine-tune.
- No NMS tuning exposed (uses rfdetr default at IoU 0.7). Pass `--conf` to filter low-confidence detections instead.
