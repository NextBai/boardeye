# PCB Detect_Inference -- RF-DETR-Large Inference (Deploy Anywhere)

Standalone inference package for the SOTA PCB defect detector. Trained on DsPCBSD+ (9-class, 226x226 PCB surface defects), achieves **mAP@0.5:0.95 = 0.5397** (EMA, evaluated end-to-end with `pycocotools` on the 2051-image val split).

## Quickstart

### CLI inference

```bash
# 1. Install dependencies (one-time, versions are pinned for reproducibility)
pip install -r infer/requirements.txt

# 2. Run inference on a directory of images
python infer/infer.py --weights infer/checkpoint_best_ema.pth --input /path/to/images/

# 3. Run on individual images
python infer/infer.py --weights infer/checkpoint_best_ema.pth --input img1.jpg img2.png

# 4. Adjust confidence threshold
python infer/infer.py --weights infer/checkpoint_best_ema.pth --input ./test/ --conf 0.5
```

### WebAPP (browser demo)

```bash
# 1. Install webapp dependencies
pip install -r infer/requirements.txt

# 2. Launch the webapp
python -m webapp.app

# 3. Open http://127.0.0.1:5000 in your browser
```

### Evaluate on DsPCBSD+ val set

```bash
python infer/eval_val.py --weights infer/checkpoint_best_ema.pth --batch-size 16
```

## Contents

```
PCB Detect_Inference/
├── README.md                  # This file
├── Dockerfile                 # CUDA 12.8 + Python 3.12
├── infer/
│   ├── infer.py               # Main inference script (CLI, batched, robust)
│   ├── eval_val.py            # Pycocotools mAP / per-class AP evaluation
│   ├── eval_ci.py             # Multi-seed CI evaluation
│   ├── class_names.json       # Class labels + measured SOTA metrics (single source of truth)
│   ├── requirements.txt       # Pinned Python dependencies
│   ├── checkpoint_best_ema.pth# SOTA weights (134 MB, v11a ep9, EMA)
│   └── eval_results.json      # Full pycocotools stats from the latest val run
├── webapp/
│   ├── app.py                 # Flask + SocketIO entry
│   ├── pipeline.py            # Inference pipeline wrapper
│   ├── config_webapp.py       # Centralized config (rate limit, CORS, thresholds)
│   ├── templates/index.html   # Browser UI
│   └── static/                # CSS, JS, vendor/
└── tests/
    ├── test_smoke.py          # Inference smoke tests (no torch)
    └── test_webapp.py         # Webapp endpoint tests
```

## CLI options

| Flag | Default | Description |
|---|---|---|
| `--weights` | (required) | Path to `.pth` checkpoint |
| `--input` | (required) | One or more image files or directories |
| `--output` | `predictions.json` | Output JSON path (COCO format) |
| `--annotated-dir` | `annotated/` | Output directory for annotated PNGs |
| `--conf` | `0.3` | Confidence threshold (0.0-1.0) |
| `--nms-iou` | `0.7` | NMS IoU threshold |
| `--device` | `cuda` if available else `cpu` | Inference device |
| `--batch-size` | `8` | Inference batch size |
| `--dtype` | `fp16` | `fp16` (GPU) or `fp32` (CPU / Mac) |
| `--no-annotated` | (off) | Skip drawing annotated PNGs |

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

## Performance (measured on DsPCBSD+ val set, 2051 images)

| Metric | Value |
|---|---|
| mAP@0.5:0.95 (EMA) | **0.5397** |
| mAP@0.5 | 0.8677 |
| mAP@0.75 | 0.5710 |
| AP_small / medium / large | 0.4563 / 0.6012 / 0.7386 |
| AR@1 / @10 / @100 | 0.4321 / 0.6589 / 0.6895 |

## WebAPP security features

- **MAX_CONTENT_LENGTH**: 16 MB per request
- **Rate limiting**: 5 requests per minute per IP (in-memory token bucket)
- **CORS**: configurable via `WEBAPP_CORS_ORIGINS` env var (default: same-origin only)
- **Health endpoint**: `/health` returns 503 if model not loaded, 200 if ready
- **Local vendor**: socket.io-client loaded from local static/vendor/ with SRI integrity

## Hardware

- **Trained on**: NVIDIA RTX 5090 (32 GB, Blackwell SM 120), Windows 11
- **Inference**: Works on any CUDA-capable GPU (>= 6 GB VRAM recommended) or CPU (slower)
- **Measured throughput on RTX 5090 + FP16 + batch=16**: ~214 img/s on 226x226 val split

## Limitations

- Trained on 226x226 PCB images. For very different resolutions or domains, fine-tune from `checkpoint_best_ema.pth` rather than using out-of-the-box.
- Single-class model (9 PCB defects). For other defect types, collect labeled data and fine-tune.
- No cross-dataset evaluation. The mAP numbers above are on DsPCBSD+ only.
