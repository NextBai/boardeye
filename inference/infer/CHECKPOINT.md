# WebAPP checkpoint — pre-frontend

**Date**: 2026-07-30
**Phase**: Backend hardening COMPLETE → Frontend design EXECUTION starts now

---

## Completed (in `<LOCAL_PATH>研究資產\PCB Detect_Inference\infer\`)

### Bug fixes (all CONFIRMED + tested)
- **B1** `--conf` now actually applied (`threshold=` not `confidence=`)
- **B2** multi-directory input → COCO output resolves correctly
- **B3** per-batch + per-image try/except, no total failure
- **C3** PIL file handle leak fixed (`with Image.open()`)
- **C4** GPU→CPU sync done once per result (not per detection)
- **C5** cls_id bounds check
- **C6** w,h=0,0 fallback removed
- **C7** text label above bbox (no y=0 clipping)
- **C9** class_names.json is single source of truth
- **C10** Okabe-Ito colorblind-safe 9-color palette
- **C12** recursive glob + 7 extensions + dedup

### Architecture
- `infer.py` (380 lines): batched inference, `optimize_for_inference(batch_size=N)`, short-final-batch fallback via `remove_optimized_model`, **new `run_inference_stream()` generator** for WebAPP
- `eval_val.py`: pycocotools-based mAP + per-class AP, 2051 val images
- `eval_ci.py`: multi-seed CI (mean/std/95% CI via Student's t) — **background task bjru35pat running 3 seeds (0/1/2)**, will write `eval_results_ci.json` when done
- `eval_results.json`: existing single-seed baseline (mAP@0.5:0.95 = 0.5397)
- `requirements.txt`: pinned (rfdetr==1.8.3, torch==2.11.0, etc.)
- `README.md` + `class_names.json`: updated with real measured metrics, per-class AP table

### Measured metrics (single seed, on RTX 5090)
- mAP@0.5:0.95 = 0.5397, mAP@0.5 = 0.8677, mAP@0.75 = 0.5710（`class_names.json` → `mAP@0.75`；舊版本檔誤植 0.5715，已修正）
- 9-class AP table in `class_names.json`
- 214 img/s on 226×226 (FP16 + batch=16)

---

## Design plan (PCB Workbench)

**Subject**: Standalone demo WebAPP for the Lawrence PCB-AOI RF-DETR project
**Audience**: 推甄訪客 (prospective grad-school visitors)
**Device**: Desktop-only (≥ 1024px); < 1024 shows "use desktop" notice — no mobile grid
**Input**: Free upload (drag / click / paste), no preloaded samples
**Signature**: 9 個幾何印章 + 掃描線 + PCB 工作台 layout

### Tokens
- **Color**: substrate #0D1A14, copper #B87333, silk #E8E2D0, silk-dim #8A8472, solder #C9D7E8, flux #3D4A3F
- **9 個印章** (shape + color, colorblind-safe by geometry): SH●, SP◯, SC■, OP□, MB▲, HB△, CS◆, CFO★, BMFO◇
- **Type**: JetBrains Mono (display + data) + Inter (body)

### Layout (3-zone + status bar)
- Top: status bar (machine ID + live metric)
- Left 70%: workbench canvas (drop zone, scanned image, drawn stamps)
- Right 30%: control panel (sticky: drop zone / batch / conf / start / results / log / throughput)

### Avoided AI defaults
- ❌ cream+terracotta
- ❌ near-black+acid-green
- ❌ broadsheet
- ❌ "big number + small label + gradient" hero
- ❌ spinner (use scan line instead)

---

## Stack
- **Backend**: Flask + Flask-SocketIO + eventlet
- **Frontend**: vanilla HTML/CSS/JS (no framework — keeps it inspectable, fast, no build step)
- **Model**: shared singleton, 1× warmup dummy batch at app startup
- **Pipeline**: refactored to call `infer.run_inference_stream()` and emit socket events

## File layout
```
infer/
├── infer.py              # existing, now has run_inference_stream
├── eval_val.py           # existing
├── eval_ci.py            # existing
├── eval_results.json     # existing
├── eval_results_ci.json  # coming from background task
├── checkpoint_best_ema.pth
├── class_names.json
├── requirements.txt
├── README.md
└── webapp/               # NEW — sibling of infer.py
    ├── app.py            # Flask + SocketIO entry
    ├── pipeline.py       # model wrapper + warmup
    ├── templates/
    │   └── index.html
    └── static/
        ├── style.css
        └── app.js
```

---

## Next steps
1. `webapp/pipeline.py` — model wrapper, warmup, single shared instance
2. `webapp/app.py` — Flask + SocketIO, upload route, scan route, events: `progress` / `detection` / `log` / `done`
3. `webapp/templates/index.html` — 3-zone workbench
4. `webapp/static/style.css` — PCB tokens + 9 stamps + scan line
5. `webapp/static/app.js` — drag/click/paste upload + socketio + bidirectional stamp↔result linking
6. Verify: start eventlet server, upload 1 image, confirm progress + detection + done events arrive
7. After background CI task finishes, wire mAP ± CI into the page header

## Outstanding
- Multi-seed CI results (background bjru35pat)
- Real desktop browser visual test (need user to confirm)
- `webapp` directory doesn't exist yet — need to create
