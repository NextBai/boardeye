# 系統架構與資料流 / Architecture & Data Flow

> 工業檢測研究用途。本頁只描述**倉內實際存在**的模組與其銜接方式；每個環節都附相對路徑。

## 1. 兩個交付物 / Two Deliverables

本倉把「訓練側」與「推論側」放在同一個倉，但依賴分開管理，讓 CI 能在沒有 torch 的環境跑核心測試：

| 分區 | 相對路徑 | 依賴 | 職責 |
|---|---|---|---|
| 訓練端（核心） | `src/`、`tests/`、`pytest.ini`、`requirements.txt` | torch / rfdetr / ultralytics（測試**不需要**） | 資料前處理、模型訓練、評估工具、自訂損失、圖表重產 |
| 推論端 | `inference/`（`inference/infer/` + `webapp/` + `tests/`） | 版本**釘死**：`rfdetr==1.8.3`、`torch==2.11.0`（`inference/infer/requirements.txt`） | 可部署推論包 + 本機 WebAPP 展示 |
| 容器 | `Dockerfile`（訓練）、`inference/Dockerfile`（推論） | `nvidia/cuda:12.8.0-runtime-ubuntu24.04` + Python 3.12 | CUDA 環境打包 |

## 2. 端到端資料流 / End-to-End Flow

```mermaid
flowchart LR
  RAW["DsPCBSD+ 原始資料<br/>raw dataset (226x226, 9 cls)<br/>【不隨倉發布】"]
  AUG["augment.py<br/>copy-paste rebalance<br/>+ CLAHE/gamma/noise"]
  Y2C["yolo2coco.py / yolo_to_coco_dataset()<br/>YOLO txt → Roboflow-COCO"]
  FIX["fix_ann_filenames.py<br/>file_name += 'images/' 前綴"]
  TR["train_rfdetr.py<br/>RFDETRLarge(resolution=640)<br/>batch 4 × grad_accum 4"]
  CKPT["checkpoint_best_ema.pth<br/>EMA 權重（HF 分發）"]
  EVAL["eval_val.py<br/>pycocotools COCOeval"]
  CI["eval_ci.py<br/>seeds 0/1/2 + Student-t CI"]
  NUM["class_names.json<br/>per-class AP 記錄"]
  INF["infer.py<br/>run_inference_stream()<br/>threshold=conf"]
  COCO["predictions.json<br/>COCO results"]
  PNG["annotated/*.png<br/>Okabe-Ito 9 色框"]
  WEB["webapp/app.py<br/>Flask + SocketIO(eventlet)"]
  BR["瀏覽器工作台 UI<br/>index.html + app.js"]

  RAW --> AUG --> Y2C --> FIX --> TR --> CKPT
  Y2C -.-> EVAL
  CKPT --> EVAL --> CI --> NUM
  CKPT --> INF --> COCO
  INF --> PNG
  COCO -.-> WEB
  CKPT --> WEB --> BR
```

節點對應的真實檔案：`src/data/augment.py`、`src/data/yolo2coco.py`、`src/training/train_rfdetr.py`、`src/fix_ann_filenames.py`、`inference/infer/eval_val.py`、`inference/infer/eval_ci.py`、`inference/infer/class_names.json`、`inference/infer/infer.py`、`inference/webapp/app.py`、`inference/webapp/templates/index.html`、`inference/webapp/static/app.js`。

## 3. 模型本體 / The Detector

| 層 | 內容 | 倉內證據 |
|---|---|---|
| Backbone | DINOv2 ViT-L（網際網路規模預訓練），**權重全數保留** | `src/training/train_rfdetr.py` docstring；`inference/infer/class_names.json` → `model: RF-DETR-Large` |
| Encoder–Decoder | LW-DETR 架構（RF-DETR 實作） | `requirements.txt` / `inference/infer/requirements.txt` 的 `rfdetr` |
| Matching | 二分圖 one-to-one 匹配 → **端到端免 NMS** | `inference/infer/infer.py`：僅傳 `threshold=conf`，無 IoU 抑制程式碼（見 `docs/results.md` 第 6 節） |
| Head | 偵測頭由 COCO 90 類**重初始化**為 PCB 9 類 | `inference/infer/infer.py` docstring（`RFDETRLarge(pretrain_weights=…)` 處理 head mismatch） |
| 輸入 | 訓練 640 × 640／釋出權重推理 704 × 704（原圖 226 × 226） | `--resolution 640` 見 `docs/reproduction.md` 3；`infer.py` 與 `demo/app.py` 都以 `RFDETRLarge(pretrain_weights=…)` 載入且不傳 `resolution`，因此走 L 的預設推理解析度 704。`class_names.json` 的 `input_resolution: 640` 記錄的是**訓練**解析度，不是推論解析度；匯出的 ONNX 靜態輸入維度 `[1,3,704,704]` 與瀏覽器端對 PyTorch 基準逐框一致（平均 IoU 1.0）都支持這個讀法。 |
| 輸出 | 每張圖的框集合（xywh + score + category_id），類序固定 `SH, SP, SC, OP, MB, HB, CS, CFO, BMFO` | `inference/infer/class_names.json`、`src/data/yolo2coco.py` 的 `NAMES` |
| 訓練設定 | AdamW、bf16 mixed precision、effective batch 16、逐階段 resume `checkpoint_best_ema.pth` | `src/training/train_rfdetr.py`（`batch`／`grad-accum`／`lr`／`resume`） |

**為何是最終配方**：`src/training/` 同時保留被封存的替代架構——`train.py`（YOLO26x + 自訂損失注入）、`train_dfine.py`（D-FINE-S）、`train_dinov3_pcb.py`／`train_dinov3_pcb_v2.py`（LightlyTrain DINOv3 LTDETR）。這些不是殘渣，而是 12 條路徑對照組的可執行證據（結果見 `docs/results.md` 第 4 節）。

## 4. 訓練端模組地圖 / Training-Side Module Map

| 路徑 | 職責 |
|---|---|
| `src/data/augment.py` | rarest-first running-counter copy-paste 再平衡 + per-paste 光度擾動；`--self-test` 提供 hermetic 回歸（斷言不平衡 < 2.0、無類別爆量、來源未被改動） |
| `src/data/yolo2coco.py` | YOLO + `train.txt` → COCO 目錄（symlink／copy 皆可）；docstring 留存本倉實際規模 train 11,972 / val 2,051 |
| `src/data/make_kfold.py` | k 折 yaml + `folds_manifest.json`（5-fold ensemble 的前置，實驗設計完成但未執行） |
| `src/data/compare_runs.py` | 讀 `runs/detect/<name>/per_class.json`，跨 run 對比逐類 AP50-95 / AP50 / AP75 |
| `src/training/train_rfdetr.py` | **最終配方入口**；含 `yolo_to_coco_dataset()`（自動把 YOLO 版面轉成 RF-DETR 需要的 `{split}/_annotations.coco.json` + `{split}/images/`） |
| `src/training/train.py` | YOLO26x 主線與自訂損失注入點（phase：baseline／nwd／…） |
| `src/training/train_dfine.py`、`train_dinov3_pcb*.py` | 封存架構的對照組腳本 |
| `src/losses/nwd_loss.py`、`iou_losses.py`、`supcon_head.py`、`vfl_loss.py` | NWD／NWD-IoU／SupCon mixin／WIoU v3／MPDIoU／VFL 的 DetectionModel 註冊表與實作 |
| `src/evaluation/eval_rfdetr_pth.py` | 對 `.pth`（非 `.pt`）做 pycocotools 評估；`--conf 0.001` |
| `src/evaluation/eval_perclass.py` | Ultralytics 路線的逐類 AP + 混淆矩陣 PNG |
| `src/evaluation/eval_recall_fp.py` | conf 0.01–0.90 掃描 → `recall_fp_curve.csv`（含 `miss_rate`、`fp_per_image`）與 `per_class_pr_curve.csv`；自動回報 miss<1/2/5/10% 是否可達 |
| `src/evaluation/eval_embedding_leakage.py` | ResNet50 embedding 的 train↔val 最近鄰相似度，0.95 警告／0.98 高風險 |
| `src/evaluation/eval_sahi.py`、`eval_wbf_pycocotools.py`、`eval_dfine.py` | SAHI 切片、WBF 融合（pycocotools 權威 mAP）、D-FINE 專用評估 |
| `src/visualization/regen_figures_v10.py` | 由 `metrics.csv` + val GT 重產論文圖表（13 張） |
| `src/parse_metrics.py` | stdin 讀 `metrics.csv` → 逐 epoch `mAP50_95 / EMA / mAP50` 精簡表 |
| `src/watchdog_rfdetr.py` | 長訓練守護者（輪詢 metrics.csv 的 epoch 數與 log 新舊度，結束後自動跑評估） |
| `src/fix_ann_filenames.py` | 標註檔 `file_name` 補 `images/` 前綴的一次性修復（**關鍵 bug 修復**，見 `docs/reproduction.md`） |
| `tests/test_smoke.py` | 9 項 torch-free 結構測試（含發布閘：倉內無 Coding Agent 檔） |
| `tests/test_url_allowlist.py` | 1 項：倉裡每個 Markdown 的 GitHub／Hugging Face 連結只能落在自有資產或列名上游（純字串比對，不連網） |

## 5. 推論管線 / Inference Pipeline

`inference/infer/infer.py` 的實際執行順序：

1. `_load_class_config()` — `class_names.json` 為類別**唯一來源**（`inference/tests/test_smoke.py` 斷言此事）。
2. `collect_image_paths()` — 遞回 glob 7 種副檔名（`.jpg .jpeg .png .bmp .tif .tiff .webp`）並去重。
3. `load_model(weights, device, dtype, batch_size, num_classes=9)` — `RFDETRLarge(pretrain_weights=…)`；CUDA 時 `optimize_for_inference(dtype=float16, batch_size=N)`。
4. `run_inference_stream()`（generator）— 逐批次 `model.predict(paths, threshold=conf)`；**尾批不足 batch_size 時先 `_remove_optimized_model()`** 再逐張推論（編譯後的模型綁定固定 batch）；每張圖獨立 try/except，失敗只丟 `("failed", …)` 並回空偵測，不會整批崩潰；持續 yield `progress`（done/total/rate）。
5. `_detection_to_dict()` — 只做一次 GPU→CPU 同步、cls_id 邊界檢查、w/h 為 0 時的處理、score 保留。
6. 產物 —`to_coco_format()` → `predictions.json`（`images[] / categories[] / annotations[]`，bbox 為 xywh + `score`）；`draw_boxes()` → `annotated/*.png`（Okabe-Ito 色盲安全的 9 色調色盤，標籤畫在框上方避免裁切）。

`inference/infer/predictions.json` 是**一張真實 226×226 val 影像的輸出範例**（1 張圖、2 個 MB 類偵測、score 0.8193／0.7480），留在倉裡當下線格式說明。

CLI 選項與預設值見 `inference/infer/README.md`（`--conf 0.3` 為推薦工作點，與 `class_names.json` 的 `recommended_conf_threshold` 一致）。

## 6. WebAPP / 本機展示前端

| 項目 | 內容 | 來源 |
|---|---|---|
| _stack_ | Flask + Flask-SocketIO，`async_mode` 於 import 時由 `_pick_async_mode()` 依實際安裝挑選：eventlet（設計目標）→ gevent → threading（HTTP 長輪詢退回） | `inference/webapp/app.py`、`inference/requirements_webapp.txt`、`inference/infer/requirements.txt`（釘版） |
| HTTP 路由 | `GET /`（頁面）、`GET /health`（模型未載入回 503，就緒回 200）、`POST /upload`（多檔上傳，回 `{session, files[]}`） | `app.py` |
| SocketIO 事件 | client → server：`scan`（帶 `ids`、`conf`、可帶 `session`）；server → client：`log`／`progress`／`detection`／`done`／`error` | `app.py`、`static/app.js` |
| 模型生命週期 | **單一共享實例**（`InferencePipeline`）+ 啟動 1 次暖機批次；可延遲載入或 `WEBAPP_EAGER_LOAD=1` | `inference/webapp/pipeline.py`、`app.py` |
| 並發策略 | 單一 job lock，**不真並行**：rfdetr 編譯後綁定固定 batch，尾批會 un-strip 優化模型，並行會 race。單人展示場景下吞吐已遠超需求 | `pipeline.py` docstring |
| 暫存 | 上傳寫入 process-scope `tempfile.TemporaryDirectory(prefix="pcb_workbench_")`，**程序結束即消失**；標註圖以 base64 data URL 隨 `detection` 事件傳回，**不落盤、不提供靜態網址** | `app.py` |
| 安全預設 | `MAX_CONTENT_LENGTH` 16 MB、per-IP token-bucket 限流 5 req/min（超返 429）、CORS 預設同來源（`WEBAPP_CORS_ORIGINS` 可覆寫，明確標示「勿用 `*`」）、副檔名白單、`socket.io` client 由 `static/vendor/` 本地載入 | `app.py`、`config_webapp.py`、`inference/infer/README.md` |
| 環境變數 | `WEBAPP_WEIGHTS`／`WEBAPP_DEVICE`／`WEBAPP_DTYPE`／`WEBAPP_BATCH_SIZE`／`WEBAPP_EAGER_LOAD`／`WEBAPP_WARMUP_BATCH_SIZE`／`WEBAPP_NMS_IOU`／`WEBAPP_CONF_THRESHOLD`／`WEBAPP_MAX_CONTENT_LENGTH`／`WEBAPP_RATE_LIMIT_RPM`／`WEBAPP_CORS_ORIGINS` | `config_webapp.py`、`app.py` |
| UI 設計 | 「PCB AOI 工作台」編輯器式版面：拖放／點選／剪貼簿貼上上傳、掃描線進度（不用 spinner）、放大工具列（1.0×／fit）、9 個幾何**印章**圖元對應 9 類（色盲安全：靠形狀而非顏色區分）、每個框是可點擊的 `<button>` 與右側結果清單雙向連動、`skip-link` 無障礙跳轉 | `templates/index.html`、`static/style.css`、`static/app.js` |
| 桌機限定 | 設計目標為 ≥1024 px 桌面瀏覽器；不適用手機 | 作者展示設計紀錄 |

## 7. 測試地圖 / Test Layout

| 套件 | 指令 | 涵蓋 |
|---|---|---|
| 訓練端（torch-free） | 倉根 `pytest` → **10 passed** | `tests/test_smoke.py`：9 類清單與順序、類別說明齊全、`eval_rfdetr_pth.py`／`inference/infer/infer.py` 有 argparse、`train_rfdetr.py` 有 `--epochs/--batch/--lr/--resume`、`train.py` 有 `--epochs/--batch/--lr`、**全部 .py 可通過 `ast.parse`**（含 webapp）、**推論交付物只有一份權威路徑**、**倉內無 Coding Agent 檔**；另有 `tests/test_url_allowlist.py`（1 項）擋下白名單外的 GitHub／Hugging Face 連結 |
| 推論端 | `cd inference && pytest` → **8 passed** | `inference/tests/test_smoke.py`（8 項）：class_names 9 類、`config_webapp.py` 常數齊全、`eval_val.py`／`eval_ci.py` 有 `--val-dir`、`infer.py` 有 `--nms-iou`、類別不寫死（需引用 `class_names.json`）、**.py 內無硬編碼本機使用者目錄**、全檔語法檢查（以上 8 項即實測 passed 數）；另 `test_webapp.py` 有 5 項（見下） |
| WebAPP 端點 | 需 flask **與** flask-socketio | `test_webapp.py` 以 `unittest.mock` 假 pipeline 測 `/health` 503／200、`/upload` 400／空檔 400、限流 429；兩者缺一即由 `inference/tests/conftest.py` 整檔跳過（`collect_ignore_glob`）。CI 的 inference job 兩個都裝，因此這 5 項在 CI 實際執行並走 threading 退回模式 |

CI 的兩個 job 差別、以及「為何發布樹上部分測試不會執行」的說明，見 `README.md` 第 7 節。

## 8. 已知架構債 / Known Debt（刻意保留並記錄）

1. **`--nms-iou` 為 no-op 參數**（保留因測試斷言其存在）——見 `docs/results.md` 第 6 節。
2. **`class_names.json` 的 `class_descriptions` 與上游論文定義有落差**——見 `docs/dataset-sources.md` 第 6 節。
3. **Windows 專屬 workaround 散布於碼**：`tensorboard=False`、`progress_bar="tqdm"`（避 rich cp950 崩潰）、`sys.stdout.reconfigure(encoding="utf-8")`。這些在 Linux CI 上非必需，但保留了當時的真實約束。

---

## English summary

The repository ships two coupled artifacts. The **training side** (`src/`) is a full research pipeline: `src/data/augment.py` rebalances DsPCBSD+ with a rarest-first running-counter copy-paste scheme plus per-paste CLAHE/gamma/noise, keeping validation images original-only; `src/data/yolo2coco.py` and `yolo_to_coco_dataset()` inside `src/training/train_rfdetr.py` emit the Roboflow-COCO layout RF-DETR expects; `src/training/` retains every abandoned branch (YOLO26x with NWD/WIoU/MPDIoU/SupCon/VFL injected losses, D-FINE-S, DINOv3 LTDETR) so the eleven-path archived-ablation table remains executable rather than anecdotal. The detector itself is RF-DETR-Large: a DINOv2 ViT-L backbone carried over intact, an LW-DETR encoder–decoder, one-to-one Hungarian matching (hence **no NMS anywhere in the shipped path**), and a detection head re-initialised from COCO's 90 classes down to the 9 PCB classes, trained at 640 × 640 and, because neither `infer.py` nor `demo/app.py` passes a `resolution` override to `RFDETRLarge(pretrain_weights=…)`, inferring at the Large preset of 704 × 704 (the exported ONNX carries that as its static input dimension). The **inference side** (`inference/`) is the hardened deployable: `infer.py` reads classes exclusively from `class_names.json`, globs seven extensions recursively, loads the checkpoint via `RFDETRLarge(pretrain_weights=…)` with `optimize_for_inference(fp16, batch_size)`, and drives a generator-based streaming loop that strips the compiled model for the short final batch and isolates per-image failures; it emits COCO-format `predictions.json` (a real one-image example is kept at `inference/infer/predictions.json`) and Okabe-Ito colour-blind-safe annotated PNGs. `inference/infer/eval_val.py` + `eval_ci.py` are the authoritative measurement path (pycocotools, `--conf 0.001`, seeds 0/1/2 with `cudnn.deterministic=True`). The optional demo is a single-worker Flask + SocketIO workbench (eventlet when installed, threading long-polling otherwise) with one shared, pre-warmed model instance behind a job lock, in-memory temporary uploads only (results return as base64 data URLs, never written to a served path), 16 MB body limit, per-IP 5 req/min token bucket, same-origin CORS default, locally vendored socket.io client, and a nine-geometric-stamp UI where every box is a focusable button. Tests are deliberately torch-free (7 training-side at the repo root, 8 inference smoke checks, plus 5 webapp checks that `conftest.py` drops only when flask or flask_socketio is missing — the CI inference job installs both, so all 13 run there), and the three pieces of known debt — the no-op `--nms-iou`, the class-description drift against the upstream paper, and the Windows-specific workarounds — are documented instead of quietly removed.
