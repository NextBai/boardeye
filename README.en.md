# BoardEye — Nine-Class PCB Surface Defect Detection (Industrial Inspection Research Use)

[![CI](https://github.com/NextBai/boardeye/actions/workflows/ci.yml/badge.svg)](https://github.com/NextBai/boardeye/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Python 3.12](https://img.shields.io/badge/python-3.12-blue.svg)](https://www.python.org/downloads/)
[![Model](https://img.shields.io/badge/🤗-model-yellow)](https://huggingface.co/LawrenceBai/boardeye)
[![Live demo](https://img.shields.io/badge/HF%20Space-live__demo-brightgreen)](https://huggingface.co/spaces/LawrenceBai/boardeye-demo)
[![Results board](https://img.shields.io/badge/HF%20Space-results__board-orange)](https://huggingface.co/spaces/LawrenceBai/boardeye-results)

> **Scope statement**: this repository is an academic showcase for **industrial inspection research**. It is not a commercial AOI (automated optical inspection) solution, and it makes **no** claim of being error-free or ready for production deployment.
>
> **Zero-install preview**: the headline metrics, per-class AP, the class-frequency inversion, the ceiling probes and the eleven archived paths are rendered into a bilingual, fully static results board hosted on a free Hugging Face **Static** Space (free CPU hours for Gradio or Docker Spaces require PRO, which is why the showcase ships as a dependency-free page): <https://huggingface.co/spaces/LawrenceBai/boardeye-results>.
>
> **Live demo (inference runs in the visitor's browser)**: <https://huggingface.co/spaces/LawrenceBai/boardeye-demo> — the same checkpoint exported to ONNX and executed with onnxruntime-web on the visitor's own device (WebGPU first, WASM fallback), so **images are never uploaded** and there is no queue or server cost. The first visit downloads 121.6 MB of weights into the browser cache; repeat visits measured 4.4 s to ready, cold start 14.3 s, 2.7–5.0 s per image, and all five built-in examples reproduce the local PyTorch baseline box counts. For GPU, batch runs or code changes, use the Python (Gradio) version under `demo/`.

## 1. Abstract

Visual inspection of PCB production lines still leans on human judgement or on detectors that need a post-hoc NMS stage, and on 226 × 226 industrial frames defects are frequently smaller than 20 pixels while the nine classes are badly unbalanced — the validation split carries between 169 and 929 GT boxes per class, a 5.5× spread (source: `docs/results.md` §2) — which makes recall and localisation hard to hold at the same time. This repository fine-tunes **RF-DETR-Large** (DINOv2 ViT-L backbone + LW-DETR encoder–decoder, 640 × 640 training resolution with the released checkpoint inferring at 704 × 704, end-to-end and NMS-free) on the public **DsPCBSD+** dataset through a three-stage relay (v8 → v9 → v11a, ten logged epochs; source: `docs/results.md` §4.1), reaching **mAP@0.5:0.95 = 0.5397 and mAP@0.5 = 0.8677** measured with pycocotools on **2,051 validation images / 4,092 GT boxes** (source: `inference/infer/class_names.json`), and publishes the archived alternative paths together with the ceiling judgement, so the reader sees the whole decision process rather than only the best single number.

## 2. Key Results

- **Delivers nine-class end-to-end detection**: mAP@0.5:0.95 = 0.5397, mAP@0.5 = 0.8677, mAP@0.75 = 0.5710 under the pycocotools protocol (IoU 0.50:0.95, `maxDets=100`, 9 classes) over the DsPCBSD+ validation split of 2,051 images and 4,092 GT boxes (source: `inference/infer/class_names.json`; protocol defined in `inference/infer/eval_val.py`).
- **Quantifies the small-defect penalty**: AP_small = 0.4563, AP_medium = 0.6012, AP_large = 0.7386, a 0.2823 gap that measures exactly what "226 × 226, sub-20 px defects" costs (source: `inference/infer/class_names.json`).
- **Establishes inference determinism**: re-evaluation across seeds 0/1/2 with `cudnn.deterministic=True` yields std = 0 and a 95 % CI collapsing to 0 (t critical value 4.303), so the released weights plus inference path are reproducible rather than a lucky single run (source: `inference/infer/class_names.json` → `multi_seed`, `inference/infer/eval_ci.py`).
- **Measures the miss-vs-false-alarm tendency**: on a 500-image validation subset at conf = 0.3 the deployment-oriented evaluation records 245 missed defects against 103 false positives (FN:FP ≈ 2.38:1), with overall Recall 0.757 / Precision 0.881 / F1 0.814 — the model is currently **miss-dominant**, consistent with the low AP_small (author-recorded, not independently re-reviewed; source: `inference/infer/eval_500.py`, aggregated in `docs/results.md` §3.1).
- **Publishes the failure catalogue**: implementations of every archived path (SAHI, 5-fold WBF ensemble, NWD/WIoU/MPDIoU/SupCon/VFL custom losses, the 768-resolution P2 head, D-FINE-S, DINOv3 LTDETR, distillation) remain in the repository together with their preliminary results and archival reasons. Eleven of them are tabled in `docs/results.md` §4.3 and thirteen are listed in `docs/notes/02-archived-directions.md`; the difference is the two early RF-DETR probes (RF-DETR-S at epoch 0, RF-DETR-L at 512 px interrupted at epoch 1) that were stopped before convergence and appear only in the notes. Because most never reached convergence, they are preliminary tests rather than verdicts and must not be quoted as proven dead ends. The embedding-leakage check (`src/evaluation/eval_embedding_leakage.py`) sits outside this catalogue: it is a ceiling diagnostic that measured train↔val near-duplication (only 1.61 % of pairs above 0.98), not a rejected detection route.

## 3. Architecture

```mermaid
flowchart LR
  A["DsPCBSD+ raw dataset<br/>226×226, 9 classes<br/>not shipped"]
  B["augment.py<br/>copy-paste rebalance"]
  C["yolo2coco.py / fix_ann_filenames.py<br/>convert to Roboflow-COCO"]
  D["train_rfdetr.py<br/>RF-DETR-Large 3-stage relay"]
  E["checkpoint_best_ema.pth<br/>EMA weights (from HF)"]
  F["eval_val.py + eval_ci.py<br/>pycocotools re-eval + 3-seed CI"]
  G["infer.py<br/>NMS-free inference"]
  H["predictions.json + annotated/*.png<br/>COCO results + annotated images"]
  I["webapp/app.py<br/>local demo workbench"]

  A --> B --> C --> D --> E
  C -.-> F
  E --> F
  E --> G --> H
  E --> I
```

Three design decisions worth knowing up front (details in [`docs/architecture.md`](docs/architecture.md)):

1. **NMS-free**: RF-DETR emits final boxes through bipartite one-to-one matching; there is no IoU-suppression code anywhere in the shipped path.
2. **Validation stays original-only**: synthetic paste-ups from `src/data/augment.py` enter `train` only; `val` always points back to the original 2,051 images, otherwise every mAP loses comparability.
3. **Training and inference dependencies are separated**: the core test suite runs without torch, which keeps CI checks meaningful on free runners.

## 4. Results

Evaluation protocol: DsPCBSD+ **validation split**, **2,051 images / 4,092 GT boxes**, pycocotools `COCOeval`, IoU 0.50:0.95 (step 0.05), 9 classes, `maxDets=100`, detection threshold `--conf 0.001`. Source: `inference/infer/class_names.json` (the totals and every AP/AR figure); the per-class **GT support column** is tabled in `docs/results.md` §2, where it is graded author-recorded because the validation annotation file itself is not shipped — `eval_val.py` prints those counts after you download the data.

| Class code | Defect (per `class_descriptions` in this repo) | GT boxes in val | AP@0.5:0.95 | AP@0.5 |
|---|---|---:|---:|---:|
| SH | solder hole | 169 | 0.5805 | 0.9283 |
| SP | spurious copper | 929 | 0.4025 | 0.8611 |
| SC | short circuit | 285 | 0.5446 | 0.8440 |
| OP | open circuit | 338 | 0.5623 | 0.9087 |
| MB | mouse bite | 546 | 0.4276 | 0.8306 |
| HB | hole breakout | 608 | 0.8321 | 0.9770 |
| CS | copper splash | 448 | 0.5167 | 0.7769 |
| CFO | conducting filament | 423 | 0.4868 | 0.7758 |
| BMFO | burnt mark / fake open | 346 | 0.5006 | 0.9004 |
| **Overall mAP** | — | **4,092** | **0.5397** | **0.8677** |

Additional metrics under the same protocol: mAP@0.75 = 0.5710, AP_small = 0.4563, AP_medium = 0.6012, AP_large = 0.7386, AR@1 = 0.4321, AR@10 = 0.6589, AR@100 = 0.6895.

*The per-class means differ from the overall mAP by about 1e-3 (0.5393/0.8670 vs 0.5397/0.8677) because `eval_val.py` filters pycocotools' -1 placeholders with `arr[arr > -1]`; see [`docs/results.md`](docs/results.md) §2.*

**Reference point (not a controlled baseline)**: the upstream paper reports Co-DETR 0.492 and YOLOv6-L6 0.514 on the same split but at a different input resolution, so 0.5397 exceeding both is a **directional** comparison (source: `docs/dataset-sources.md` §2).

Full ablations, training context, error analysis and confidence boundaries: [`docs/results.md`](docs/results.md).

## 5. Quick Start

### 5.1 Install dependencies

```bash
git clone https://github.com/NextBai/boardeye.git
cd boardeye
python -m venv .venv && . .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt                   # training side (loose pins)
pip install -r inference/infer/requirements.txt   # inference side (exact pins) - use this for deployment
```

### 5.2 Get the weights (one Hugging Face CLI line)

```bash
huggingface-cli download LawrenceBai/boardeye checkpoint_best_ema.pth --local-dir inference/infer
```

### 5.3 Run inference and tests

```bash
cd inference
python -m infer.infer --weights infer/checkpoint_best_ema.pth --input path/to/images --conf 0.3 \
    --output predictions.json --annotated-dir annotated   # --input also accepts a list of files
python -m webapp.app          # local demo workbench -> http://127.0.0.1:5000
pytest                        # inference suite: 8 passed locally (test_webapp.py is skipped when flask / flask-socketio are absent); CI installs both and runs 13
cd .. && pytest               # core suite: 14 passed (torch-free; includes the demo-asset and URL-allowlist gates)
cd demo && pip install -r requirements.txt && python app.py   # Python/Gradio demo -> http://127.0.0.1:7860
```

For the full from-scratch flow (dataset download, rebalancing, COCO conversion, three-stage relay, pycocotools re-evaluation) see [`docs/reproduction.md`](docs/reproduction.md).

## 6. Testing & CI

Measured on Python 3.12.10, on a **published tree that contains neither the dataset nor the weights**.

| Location | Command | Measured result | Coverage |
|---|---|---|---|
| repo root (training side) | `pytest` | **14 passed** | `tests/test_smoke.py` (9 checks) plus `tests/test_url_allowlist.py` (1) plus `tests/test_demo_examples.py` (4): nine-class list and order, class descriptions present, key scripts expose CLI arguments, every `.py` passes `ast.parse`, no Coding Agent files, every GitHub/Hugging Face link stays on the allowlist across `.md`/`.py`/`.html`/`.js`/`.json`/`.yml`/`.yaml`/`.css`, and the five `demo/` example images are really committed with SHA-256 matching `provenance.json` |
| `inference/` | `cd inference && pytest` | **8 passed** locally, **13** in CI | 8 checks in `inference/tests/test_smoke.py` (including "no hard-coded local user directory"); `test_webapp.py` adds 5 more, whole-file skipped only when flask or flask_socketio is missing |
| whole tree | `python -m compileall -q .` | **exit 0** | every Python file compiles |
| whole tree | `python tools/zh_variant_scan.py` | **[OK] no simplified glyphs** | codepoint-by-codepoint Traditional-Chinese gate over every text file (`.md`, `.py`, `.mmd`, `.yml`, `.json`, plus extensionless `.gitignore` / `LICENSE`) |

The two GitHub Actions jobs (defined in `.github/workflows/ci.yml`):

| Job | Name | Dependencies | Contents |
|---|---|---|---|
| `core` | core tests (torch-free) | `pytest` only | `compileall` → root `pytest` → `tools/zh_variant_scan.py` glyph gate |
| `inference` | inference tests (CPU) | CPU torch, numpy, pillow, requests, flask, flask-socketio | `cd inference && pytest` (including the 5 `test_webapp.py` checks) |

**Skip conditions**: `inference/tests/conftest.py` drops `test_webapp.py` entirely via `collect_ignore_glob` when either flask or flask_socketio cannot be imported; the CI inference job installs both, so those 5 checks really execute there. `webapp/app.py` resolves its SocketIO transport at import time (`_pick_async_mode`), so it imports and serves fine without eventlet — progress events then fall back to HTTP long-polling instead of a WebSocket. Consequently, tests that touch a real model forward pass only run in environments that have **both torch and the weights**; on this published tree (no data, no weights) some inference tests are never reached, and the pass counts above are everything that can execute there.

## 7. Data Licensing

This repository ships **no** raw images, annotation files or model weights (see `.gitignore`); the dataset must be fetched from upstream by the user, and the weights are distributed through Hugging Face rather than Git. DsPCBSD+ was published by Lv et al. (2024) on Figshare under **CC BY 4.0** (Figshare DOI `10.6084/m9.figshare.24970329.v1`; redistribution and adaptation allowed, **attribution required**), while the code is MIT — the two licenses must not be conflated. Download steps, checksums, the four reasons for not vendoring the data, and the list of in-repo data-preparation scripts are in [`docs/dataset-sources.md`](docs/dataset-sources.md).

## 8. Limitations & Disclaimer

1. **Research use only; no commercial or zero-false-alarm guarantee**: nothing here was validated on a production line, no industry certification was pursued, and no risk assessment was done for cost-sensitive AOI operating points. `docs/results.md` §3.1 shows the model is currently **miss-dominant** (FN:FP ≈ 2.38:1), so deploying it as-is would let defects through.
2. **Protocol boundaries**: every number comes from a **single validation split** (no independent test set), and RF-DETR's `ModelCheckpoint` selects checkpoints by `ema_mAP_50_95` on that same split, so 0.5397 carries a mild model-selection optimism. The dataset originates from a single upstream source, which cannot demonstrate cross-fab or cross-illumination generalisation.
3. **Evidence grades differ**: the pycocotools re-evaluation figures in §4 are grade-A reproducible evidence, whereas the per-epoch training log, the 500-image TP/FP/FN breakdown and the archived paths in §2 are **grade-C author records (not independently re-reviewed)**; their `metrics.csv` and `runs/` are excluded by `.gitignore` and are not shipped, so cite them accordingly.
4. **Correct reading of the multi-seed result**: std = 0 means the weights plus inference path are reproducible on one machine with one library stack and determinism enabled. It does **not** imply cross-hardware or cross-cuDNN reproducibility, nor zero uncertainty in accuracy.
5. **Reproduction boundary**: the intermediate checkpoints (v8/v9 `checkpoint_best_ema.pth`) are not released, D-FINE and DINOv3 LTDETR need their own external dependencies, and `yolo_to_coco_dataset()` in `src/training/train_rfdetr.py` must be followed by `src/fix_ann_filenames.py` before validation data loads (see [`docs/reproduction.md`](docs/reproduction.md) §7).
6. **Class-definition drift**: the English `class_descriptions` in `class_names.json` do not fully match the upstream paper's definitions (notably MB/HB and BMFO). This repository keeps the original fields untouched to avoid breaking existing outputs, and therefore uses **codes only** in the README and docs (see `docs/dataset-sources.md` §6).

## 9. Repository Layout

```
boardeye/
├── src/                     # training side: data, training, evaluation, losses, visualisation
│   ├── data/                # augment.py / yolo2coco.py / make_kfold.py / compare_runs.py
│   ├── training/            # train_rfdetr.py (final recipe) + 4 archived paths
│   ├── losses/              # NWD / WIoU / MPDIoU / VFL / SupCon
│   ├── evaluation/          # per-class AP, recall-FP, SAHI, WBF, embedding leakage
│   ├── visualization/       # regen_figures_v10.py
│   ├── fix_ann_filenames.py # COCO file_name prefix repair (mandatory step)
│   ├── parse_metrics.py     # metrics.csv -> compact epoch table
│   └── watchdog_rfdetr.py   # long-run supervisor
├── inference/               # inference deliverable: infer/ (CLI + evaluation protocol + 500-image deployment sweep)
├── demo/                    # Python/Gradio interactive demo (run locally) + five traceable example images
├── tests/                   # torch-free root suite (14 checks)
├── docs/                    # architecture / results / reproduction / dataset-sources
├── .github/workflows/ci.yml # two jobs: core (torch-free) + inference (CPU)
├── Dockerfile               # training image (CUDA 12.8 / Python 3.12)
└── requirements.txt         # training dependencies; pinned inference versions live in inference/infer/requirements.txt
```

## 10. Citation & License

Cite the [BoardEye v1.0.0 software archive](https://doi.org/10.5281/zenodo.25675514) by Tung-Chu Bai and Sheng-Cheng Yeh for code. The archive excludes dataset samples, predictions, weights, figures and vendored libraries. Cite the [paper](https://doi.org/10.31224/7855) for methods and results.

```bibtex
@software{bai_yeh_2026_boardeye,
  author = {Bai, Tung-Chu and Yeh, Sheng-Cheng},
  title = {BoardEye: RF-DETR-Large for Nine-Class PCB Surface Defect Detection (source code edition)},
  year = {2026},
  version = {1.0.0},
  publisher = {Zenodo},
  doi = {10.5281/zenodo.25675514},
  url = {https://doi.org/10.5281/zenodo.25675514}
}
```

Please also cite and attribute the upstream dataset (a CC BY 4.0 obligation):

```bibtex
@article{lv2024dpcbsd,
  title   = {A dataset for deep learning based detection of printed circuit board surface defect},
  author  = {Lv, Shengping and others},
  journal = {Scientific Data},
  volume  = {11},
  pages   = {811},
  year    = {2024},
  doi     = {10.1038/s41597-024-03656-8},
  note    = {Datasets: DsPCBSD and DsPCBSD+, Figshare, DOI 10.6084/m9.figshare.24970329.v1, CC BY 4.0}
}
```

Please also cite the upstream detector (the training/evaluation version `rfdetr` 1.8.3 **is an author record**: the only machine-readable version evidence in this repository is the inference-side pin `rfdetr==1.8.3` in `inference/infer/requirements.txt`, the training-side `requirements.txt` only sets a `>=1.8.0` floor, and the shipped `training_config.json` carries no package-version field at all; weights start from `Roboflow/rf-detr-large`):

```bibtex
@article{robinson2025rfdetr,
  title   = {RF-DETR: Neural Architecture Search for Real-Time Detection Transformers},
  author  = {Robinson, Isaac and Robicheaux, Peter and Popov, Matvei and Ramanan, Deva and Peri, Neehar},
  journal = {arXiv preprint arXiv:2511.09554},
  year    = {2025},
  note    = {Accepted at ICLR 2026; upstream model and package are Apache-2.0}
}
```

Full author list and download provenance for the dataset entry: `docs/dataset-sources.md` §7.

**Authorship note**: this repository is the model-side deliverable of a team course project in an electrical-engineering / computer-science context. The author's role covered model selection, the three-stage training relay, the evaluation protocol and the accompanying tooling, and that is what is recorded here; the remaining parts of the project were carried out by collaborators and are neither described nor claimed by this repository. The upstream dataset and the upstream baselines (Co-DETR, YOLOv6-L6) are the work of Lv et al. (2024), and the upstream detector RF-DETR is the work of Robinson et al. (2025) / Roboflow — this repository uses and cites both and did not take part in their development. No competition or award result is claimed for this repository. A small amount of internal preparation tooling used during development is intentionally excluded from the public repository.

**License**: the code is released under the [MIT License](LICENSE); the data and weights remain subject to their own upstream terms (see `docs/dataset-sources.md`).

Author / maintainer: NextBai (GitHub) · [nextbai.github.io](https://nextbai.github.io) · please use [GitHub Issues](https://github.com/NextBai/boardeye/issues) for feedback (no e-mail is listed).

---

Chinese version: [README.md](README.md)
