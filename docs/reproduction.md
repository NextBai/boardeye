# 重現指引 / Reproduction Guide

> 本頁目的：讓你在**自己的機器**上，用倉內腳本從公開資料集一路重建到與 `docs/results.md` 相同協定的指標。
> 逐條指令都對應倉內真實存在的檔案與參數；凡參數預設值皆抄自該檔的 `argparse` 宣告。

## 0. 先決條件 / Prerequisites

| 項目 | 需求 | 證據 |
|---|---|---|
| Python | 3.12（本倉開發與容器基底皆為 3.12） | `Dockerfile`、`inference/Dockerfile` 皆 `python3.12` |
| GPU | 訓練：≥16 GB VRAM（RF-DETR-Large @ 640、batch 4）；推論：CPU 可跑（慢） | 作者訓練紀錄的實際佔用屬 C 級；`--batch`／`--grad-accum` 可自行下調 |
| CUDA | 容器基底 `nvidia/cuda:12.8.0-runtime-ubuntu24.04` | `Dockerfile` |
| 訓練端依賴 | `rfdetr>=1.8.0`、`torch>=2.6.0`、`ultralytics>=8.3.0`、`pycocotools>=2.0.7` 等 | `requirements.txt` |
| 推論端依賴 | **釘死** `rfdetr==1.8.3`、`torch==2.11.0`、`torchvision==0.26.0`、`supervision==0.29.1`、`Pillow==12.2.0`、`pycocotools==2.0.7`、`tqdm==4.68.3`（完整清單以該檔為準） | `inference/infer/requirements.txt`（附註：rfdetr 1.8.x → 2.x 曾破壞 `predict()` 回傳形狀與類別頭重載） |
| WebAPP 依賴 | 同一份 `inference/infer/requirements.txt` 的 WebAPP 區塊釘死 Flask 3.0.3、SocketIO 前端 5.3.7、`eventlet==0.36.1`、`python-socketio==5.11.3`、`python-engineio==4.10.1`（套件全名請直接看該檔）。另有 `inference/requirements_webapp.txt`，內容為 `-r ../infer/requirements.txt`、`flask>=3.0`、`flask-socketio>=5.3`、`pillow>=10.0`、`eventlet>=0.36`，屬寬鬆版。注意 `-r` 指的是倉根 `inference/infer/requirements.txt`，該檔不含 eventlet，所以即時串流的伺服器要靠本檔這一條；缺它時 `webapp/app.py` 退回 threading 長輪詢 | `inference/infer/requirements.txt`、`inference/requirements_webapp.txt` |

```bash
git clone https://github.com/NextBai/pcb-defect-detection.git
cd pcb-defect-detection
python -m venv .venv && . .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

驗證環境（不需要 torch，也不需要模型權重）：

```bash
pytest                    # 訓練端：10 passed
cd inference && pytest    # 推論端：未裝 flask／flask-socketio 時 8 passed（test_webapp.py 由 conftest.py 整檔跳過）；CI 兩者都裝 → 13 passed
cd .. && python -m compileall -q .   # exit 0 = 全部 .py 語法可編譯
python tools/zh_variant_scan.py      # 繁體字形閘門：預期 [OK] 未發現簡體字形，命中即 exit 1
```

## 1. 取得資料 / Get the Dataset

原始資料**不在本倉**，需自行下載（授權與步驟見 `docs/dataset-sources.md`）：

```bash
mkdir -p data/raw && cd data/raw
curl -L -o DsPCBSD+.zip "https://ndownloader.figshare.com/files/44069552"
# 校驗：128,541,608 bytes；MD5 508334b65bdaea7336f4c1b5d5a80a81
unzip DsPCBSD+.zip -d DsPCBSD+
cd ../..
```

期望得到的目錄核心為 `DsPCBSD+/Data_YOLO/`（`images/train`、`images/val`、`labels/train`、`labels/val`、`data.yaml`），影像尺寸 226 × 226，9 類。

## 2. 資料前處理 / Data Preparation

### 2.1 類別再平衡（copy-paste）

```bash
python src/data/augment.py \
  --data DsPCBSD+/data.yaml \
  --out DsPCBSD+_aug \
  --target 1.0 \
  --feather 3 --min-vis 0.5 --max-obj 3 --max-extra 5000 \
  --exclude-bg SP,SC \
  --seed 42
```

參數預設值全部抄自 `src/data/augment.py`。要點：

- **rarest-first + running counter** 決定誰被複製；`--target 1.0` 表示把各類補到與最多類同量。
- 每次貼上獨立施加 CLAHE（clip 2.0、tile 8×8，機率 1.0）、gamma（0.7–1.3，機率 1.0）、高斯雜訊（sigma 5–15，機率 0.5）；`--no-photo` 可關閉光度擾動。
- `SP`、`SC` 為「多出來才有錯」的類別，預設 **不作為背景貼上來源**（`--exclude-bg`）。
- `write_merged_yaml()` 讓輸出的 `data.yaml` 之 `val` 仍指向**原始未增補**的驗證集——這是所有指標可比的前提。
- 先跑 `--dry-run` 看統計、跑 `--self-test` 做無外部資料的斷言回歸（內建斷言不平衡倍數 < 2.0）。
- 實測結果：train 由 8,208 張增至 **11,972** 張（`src/training/train_rfdetr.py` docstring 與 `src/data/yolo2coco.py` docstring 皆有記錄），val 維持 **2,051** 張。

### 2.2 轉成 RF-DETR 要的 Roboflow-COCO

兩條路，擇一：

```bash
# 路 A（推薦）：讓訓練腳本自己轉
python src/training/train_rfdetr.py --data DsPCBSD+_aug/data.yaml --out-dataset-dir DsPCBSD+_coco_rfdetr ...

# 路 B：單獨轉換（symlink，不佔雙份磁碟）
python src/data/yolo2coco.py            # 可加 --dry-run 驗證、--copy-only 改複製
```

**必做後續步驟**：轉換寫出的 `_annotations.coco.json` 中 `images[].file_name` 是**裸檔名**（`train_rfdetr.py` 第 83 行 `"file_name": img_path.name`；`yolo2coco.py` 第 184 行同），而 rfdetr 的 `build_roboflow_from_coco()` 把 `img_folder` 設為 `{split}/` 而非 `{split}/images/`，torchvision 的 `CocoDetection` 直接 `join(root, file_name)` → 驗證載入階段 `FileNotFoundError`。修復：

```bash
PCBDIR=. python src/fix_ann_filenames.py      # Windows PowerShell: $env:PCBDIR="."; python src/fix_ann_filenames.py
```

腳本會對 `train`、`valid` 兩個 split 補上 `images/` 前綴（冪等，已補過的會跳過）。

## 3. 訓練 / Training

### 3.1 最終配方：RF-DETR-Large 三階段接力

```bash
# Stage 1（v8）：從上一支 RF-DETR run 的 EMA 權重接續
python src/training/train_rfdetr.py \
  --data DsPCBSD+_aug/.resolved.yaml --model RFDETRLarge --resolution 640 \
  --epochs 3 --batch 4 --grad-accum 4 --lr 1e-4 --name rfdetr_l_640_v8 \
  --resume runs/rfdetr/rfdetr_l_pcb_v1/checkpoint_best_ema.pth

# Stage 2（v9）：接 v8 的 EMA 最佳權重，epoch 計數為**累計**，故寫 7
python src/training/train_rfdetr.py \
  --data DsPCBSD+_aug/.resolved.yaml --model RFDETRLarge --resolution 640 \
  --epochs 7 --batch 4 --grad-accum 4 --lr 1e-4 --name rfdetr_l_640_v9_smoke \
  --resume runs/rfdetr/rfdetr_l_640_v8/checkpoint_best_ema.pth

# Stage 3（v11a）：降學習率收尾，累計 11 epoch（實際評估值落在 ep8–ep10）
python src/training/train_rfdetr.py \
  --data DsPCBSD+_aug/.resolved.yaml --model RFDETRLarge --resolution 640 \
  --epochs 11 --batch 4 --grad-accum 4 --lr 5e-5 --name rfdetr_l_640_v11a_lrl \
  --resume runs/rfdetr/rfdetr_l_640_v9_smoke/checkpoint_best_ema.pth
```

三條指令都要**從倉庫根執行**：`train_rfdetr.py` 的 `yolo_to_coco_dataset()` 以 `ROOT / cfg["train"]` 解 training list、卻以 `Path(cfg["val"])` 直接解驗證目錄（相對於目前工作目錄），換目錄跑會找不到檔案。輸出固定落在 `runs/rfdetr/<--name>/`（`train_rfdetr.py` 的 `out_dir = ROOT / "runs" / "rfdetr" / args.name`），而**不是** `results/rfdetr/`；後者是作者訓練時的存放位置，屬 `.gitignore` 範圍。

關掉自動轉換、直接沿用第 2.2 節轉好的資料集時，`--data` 可改指 `DsPCBSD+_aug/data.yaml`；但腳本預設讀的是 `DsPCBSD+_aug/.resolved.yaml`（由 `src/training/train.py` 的 `_resolve_data_yaml()` 生成的絕對路徑版本），兩者都要在 2.1 節之後才存在。

協定要點（含證據位置）：

| 設定 | 值 | 證據 |
|---|---|---|
| 模型尺寸 | `--model RFDETRLarge`（choices：`RFDETRNano`／`RFDETRSmall`／`RFDETRMedium`／`RFDETRLarge`；腳本預設 `RFDETRSmall`） | `src/training/train_rfdetr.py` `argparse` |
| 輸入解析度 | 640（腳本預設 512，本配方覆寫為 640） | `inference/infer/class_names.json` → `input_resolution: 640`；`--resolution` |
| 有效批次 | 4 × 4 = 16 | `--batch`／`--grad-accum` 預設值 |
| 每 epoch 步數 | 748（= 訓練影像 11,972 ÷ 有效 batch 16，無條件捨去） | 影像數出自 `src/data/yolo2coco.py` docstring；batch 出自 `src/training/train_rfdetr.py` |
| 學習率排程 | 1e-4 → 1e-4 → 5e-5 | 逐 epoch 表見 `docs/results.md` 4.1（C 級作者紀錄；run 目錄名 `v11a_lrl` 即「lower lr」） |
| 續訓載入 | `checkpoint_best_ema.pth`，**不是** `last.ckpt` | `--resume`；理由見下方「故障排查」第 2 條。註：`--resume` 的說明文字寫「path to last.ckpt」，與本協定的實際用法不一致，以本節與 `docs/notes/04-v6-v8-chain.md` 為準 |
| 單變數原則 | 每階段只改一個旋鈕（lr 或解析度） | `docs/results.md` 4.2 的 v10／v11b／v12 對照 |


### 3.2 對照組（被封存的路徑，仍可執行）

```bash
# YOLO26x + 自訂損失（phase 對應不同 DetectionModel 類別）
python src/training/train.py --phase baseline --epochs 100 --batch 16 --lr 1e-3 --imgsz 640
python src/training/train.py --phase nwdiou --name yolo26x_nwdiou
python src/training/train.py --phase supcon_wiou --lambda-supcon 0.1

# D-FINE-S（需另裝 D-FINE 倉）／DINOv3 LTDETR（需另裝 lightly-train）
python src/training/train_dfine.py --epochs 100 --batch 16 --accum 4
PCB_DS_DIR=DsPCBSD+/Data_YOLO python src/training/train_dinov3_pcb.py
```

`--phase` 的可用值直接來自 `src/training/train.py` 的 `PHASE_MODEL`：`baseline`、`nwd`、`nwdiou`、`wiou`、`mpdiou`、`supcon_baseline`、`supcon_wiou`、`supcon_mpdiou`、`vfl`。
`train_dinov3_pcb.py`／`train_dinov3_pcb_v2.py` 的資料與輸出目錄改由環境變數 `PCB_DS_DIR`、`PCB_OUT_DIR` 提供（預設 `DsPCBSD+/Data_YOLO`、`runs/lightly_dinov3_s*`）。
各路徑的實測結果與封存原因見 `docs/results.md` 4.3。

## 4. 評估 / Evaluation

**權威協定**（本倉所有引用指標都出自這一條）：

```bash
cd inference/infer                       # 必須在這個目錄，理由見下
python eval_val.py --weights checkpoint_best_ema.pth \
  --val-dir ../../DsPCBSD+_coco_rfdetr/valid \
  --batch-size 16 --conf 0.001 --dtype fp16 --output eval_results.json
```

- **為何要 `cd inference/infer`**：`eval_val.py` 以頂層模組方式 `import infer as infer_mod` 再呼叫 `infer_mod.load_model()`。在 `inference/infer/` 下直接跑腳本時 `sys.path[0]` 就是該目錄，`import infer` 解到 `inference/infer/infer.py`（模組），一切正常；若改在 `inference/` 用 `python -m infer.eval_val`，`import infer` 會解到 `inference/infer/` 這個**套件**（其 `__init__.py` 只有一行文件字串、不轉出任何符號），隨即在 `load_model` 處 `AttributeError`。`inference/infer/class_names.json` 記錄的 `evaluation_command` 同樣以「在 `inference/infer/` 目錄裡跑」為前提。
- `--val-dir` 的 argparse 預設**不是**倉內相對路徑，而是 `<倉庫根的上一層>/PCB Detect/data/coco_rfdetr/DsPCBSD+_coco_rfdetr/valid`（`eval_val.py` 以 `Path(__file__).resolve().parent.parent.parent` 拼上一個 sibling 目錄名）。clone 出來單獨用這個倉時該路徑必然不存在，**因此 `--val-dir` 要每次顯式給定**。目錄需同時含 `_annotations.coco.json` 與 `images/`，且 `file_name` 已帶 `images/` 前綴（第 2.2 節）。
- 內部走 pycocotools `COCOeval(iouType="bbox")` → IoU 0.50:0.95、步距 0.05、9 類、`maxDets=100`，並輸出 AP_small／medium／large 與 AR@1/10/100。
- `--conf 0.001` 刻意極低：讓 COCO 的 PR 曲線自己決定工作點，而不是先用閾值截斷。
- 預設 `--dtype fp16`、`--batch-size 16`；只有 `cuda` 裝置才會觸發 `optimize_for_inference()`，CPU 會自動走 fp32 未編譯路徑，此時請加 `--dtype fp32`。
- 逐類 AP 取 `p[:, :, k_idx, 0, 2]` 後以 `arr[arr > -1]` 過濾「未匹配」的 −1 佔位，因此逐類均值與整體 mAP 會有 1e-3 級差距（說明見 `docs/results.md` 2）。

**多種子決定性 + 信心區間**：

```bash
# 同樣在 inference/infer/ 下
python eval_ci.py --weights checkpoint_best_ema.pth \
  --val-dir ../../DsPCBSD+_coco_rfdetr/valid \
  --seeds 0 1 2 --output eval_results_ci.json
```

`eval_ci.py::set_seed()` 固定 `random`／`numpy`／`torch`／`cuda`，並設 `cudnn.deterministic = True`、`benchmark = False`；區間為 `mean ± t_{k-1,0.975} · std / √k`（k=3 → t = 4.303，見 `aggregate()`）。`--val-dir` 的預設同樣是倉外的 sibling 路徑，需顯式給定。

**讀回訓練端的逐 epoch 曲線**（需要你自己跑出來的 `runs/`，倉內不附）：

```bash
python src/parse_metrics.py < runs/rfdetr/rfdetr_l_640_v11a_lrl/metrics.csv
# -> ep<n> mAP50_95=... EMA=... mAP50=...（讀 stdin，無 argparse）
```

這是「訓練迴路 EMA 峰值 0.5411（v11a epoch 9）」與「端到端重評 0.5397」的分界：前者來自 `metrics.csv` 的 `val/ema_mAP_50_95` 欄，後者來自上面那條 `eval_val.py`。兩者定義不同，請勿互相取代（`docs/results.md` 4.1 有完整對照）。


**其他評估工具**（協定不同，勿與上表混比）：

| 腳本 | 用途 | 關鍵參數 |
|---|---|---|
| `src/evaluation/eval_rfdetr_pth.py` | 對 `.pth`（非 Ultralytics `.pt`）做 pycocotools 評估 | `--coco-json`／`--img-dir`／`--weights`／`--conf 0.001`／`--name`；未給資料路徑時會以 `DeprecationWarning` 退回倉內預設版面 |
| `src/evaluation/eval_perclass.py` | Ultralytics 路線逐類 AP + 混淆矩陣 | `--weights`（必填）、`--imgsz 640`、`--batch 32` |
| `src/evaluation/eval_recall_fp.py` | 產線工作點掃描（Recall–FP） | `--weights`、`--imgsz 640`、`--iou 0.5`、`--name` |
| `src/evaluation/eval_wbf_pycocotools.py` | 多模型 WBF 融合（pycocotools 為準） | `--weights`（多個）、`--wbf-iou 0.55`、`--iou-nms 0.7`、`--name` |
| `src/evaluation/eval_sahi.py` | 切片輔助推論 | `--slice-size 112`、`--overlap 0.2`、`--conf 0.001` |
| `src/evaluation/eval_embedding_leakage.py` | train↔val 近重複檢測 | `--device cpu`、`--topk 3`、`--out runs/detect/embedding_leakage` |
| `src/data/compare_runs.py` | 跨 run 逐類比較 | `python src/data/compare_runs.py <run1> <run2> ...`（讀 `runs/detect/<name>/per_class.json`） |
| `src/parse_metrics.py` | `metrics.csv` → 逐 epoch 精簡表 | `python src/parse_metrics.py < runs/rfdetr/<run>/metrics.csv`（讀 stdin，無 argparse） |
| `inference/infer/eval_500.py` | 500 張 val 子集的部署導向評估（TP／FP／FN、逐類 R／P／F1） | 無 argparse；路徑與 conf 寫死在檔內（說明見 `docs/results.md` 3.1） |
| `src/visualization/regen_figures_v10.py` | 由 `metrics.csv` + val GT 重產論文圖表 | 無 argparse；需 `matplotlib`，輸出目錄見檔內常數 |

## 5. 推論 / Inference

### 5.1 取權重

權重不在 git 倉（`.gitignore` 排除 `*.pth`／`*.pt`／`runs/`／`results/`），改由 Hugging Face 分發：

```bash
huggingface-cli download LawrenceBai/rfdetr-l-pcb-defect checkpoint_best_ema.pth --local-dir inference/infer
```

釋出的只有一個檔案，身分如下；下載後請先核對再跑評估：

| 項目 | 值 |
|---|---|
| 檔名 | `checkpoint_best_ema.pth` |
| 來源 run | `rfdetr_l_640_v11a_lrl`，epoch 9 的 EMA 副本（`docs/results.md` 4.1 表中該列以「← 本倉釋出的 checkpoint」標出） |
| 大小 | 134,267,779 bytes（128.05 MiB） |
| SHA-256 | `481c2ec0add64510a4e84b0f02efaf4273b00efcb8aa531ecaaa9f61094385b5` |

```bash
sha256sum inference/infer/checkpoint_best_ema.pth      # Windows PowerShell: Get-FileHash -Algorithm SHA256 <path>
```

同一個 HF 倉另附 `metrics.csv`（該 run 的逐 epoch 記錄）與 `training_config.json`（訓練參數快照）。**中間權重不發布**：v1／v8／v9 的 `checkpoint_best_ema.pth` 都不在倉內也不在 HF 上，第 3.1 節的兩段接力只能自行訓練取得。

### 5.2 CLI

```bash
cd inference/infer
python infer.py --weights checkpoint_best_ema.pth --input /path/to/images/ \
  --conf 0.3 --batch-size 8 --dtype fp16 --device cuda \
  --output predictions.json --annotated-dir annotated
```

參數以 `inference/infer/infer.py` 的 argparse 為準：`--input` 為必填且可給多個檔案或目錄（**沒有 `--source` 這個旗標**）；`--output` 是**單一 JSON 檔**的路徑（預設 `predictions.json`），標註圖另由 `--annotated-dir`（預設 `annotated`）指定。
產物：`predictions.json`（COCO results 結構，bbox 為 xywh 並附 `score`）、`annotated/*.png`（Okabe-Ito 色盲安全 9 色框）。
`--input` 會遞回收集 7 種副檔名並去重；單張失敗只會回報 `failed` 並寫入空偵測，不會中斷整批。
CPU 或 macOS 請改用 `--device cpu --dtype fp32`：只有 `device == "cuda"` 且 `dtype == "fp16"` 時才會呼叫 `optimize_for_inference()`，其餘組合走未編譯路徑。
`--nms-iou 0.7` 保留為相容性參數，**不影響輸出**（RF-DETR 端到端免 NMS，詳見 `docs/results.md` 6）。
`inference/infer/predictions.json`是一張 226×226 驗證影像的輸出範例，可直接拿來對照輸出格式。

### 5.3 WebAPP 展示台

```bash
cd inference
pip install -r requirements_webapp.txt
export WEBAPP_WEIGHTS=infer/checkpoint_best_ema.pth    # Windows cmd: set WEBAPP_WEIGHTS=...
python -m webapp.app
# → 瀏覽器開 http://<host>:<port>；本機預設即 http://127.0.0.1:5000
```

此處刻意用 `<host>:<port>` 佔位：`inference/webapp/app.py` 最底的 `socketio.run(...)` 把監聽位址與埠寫死為 loopback 與 5000，**沒有讀 `PORT` 環境變數**，所以放進容器或反向代理後外部連不進來。要在容器裡看，得自己把那兩個值參數化，或用 `-p` 對應到本機埠（見 5.4）。同理，限流採**記憶體 per-IP** token bucket，代理之後所有請求同 IP，該設定在公網環境下不成立——本倉只宣稱「本機可跑」，不宣稱公網可用。

`GET /health` 回 200 代表模型就緒（未載入回 503）。環境變數清單與安全預設見 `docs/architecture.md` 6。
**注意**：這是研究展示用的單一工作程序（job lock 序列化、限流 5 req/min、上傳 16 MB 上限、暫存目錄隨程序結束消失），不是生產服務。

### 5.4 Docker

```bash
# 訓練端映像（含 src/，CMD 印出評估腳本的說明）
docker build -t pcb-train .
docker run --rm --gpus all -v "$PWD:/app" pcb-train python src/training/train_rfdetr.py --help

# 推論端映像（僅 infer/ + webapp/，EXPOSE 5000，CMD python -m webapp.app）
docker build -t pcb-infer inference
docker run --rm --gpus all -p 5000:5000 -e WEBAPP_WEIGHTS=/app/infer/checkpoint_best_ema.pth pcb-infer
```

兩個 `Dockerfile` 皆以 `nvidia/cuda:12.8.0-runtime-ubuntu24.04` 為基底；推論映像只 `COPY infer/` 與 `webapp/`，因此**需在 `inference/` 下建立權重掛載或鏡像後再以 volume 蓋入**。

## 6. 測試與 CI / Tests & CI

| 位置 | 內容 |
|---|---|
| `tests/test_smoke.py`（倉根） | **9 項** torch-free 結構測試：類別清單與順序、說明齊全、`src/evaluation/eval_rfdetr_pth.py` 與 `inference/infer/infer.py` 有 argparse、`train_rfdetr.py` 有 `--epochs/--batch/--lr/--resume`、`train.py` 有 `--epochs/--batch/--lr`、全部 `.py` 可通過 `ast.parse`、推論目錄單一權威路徑、倉內無 Coding Agent 檔 |
| `tests/test_url_allowlist.py`（倉根） | **1 項**：倉裡每個 Markdown 的 GitHub／Hugging Face 連結只能落在自有資產（repo／model／Space）或明確列名的上游；比對字串前綴，不連網 |
| `inference/tests/test_smoke.py` | **8 項**：`class_names.json` 為 9 類、`config_webapp.py` 常數齊全、`eval_val.py`／`eval_ci.py` 有 `--val-dir`、`infer.py` 有 `--nms-iou`、類別不可寫死（需讀 `class_names.json`）、**.py 內無硬編碼本機使用者目錄**、全檔語法檢查 |
| `inference/tests/test_webapp.py` | **5 項**：`/health` 503→200、`/upload` 400／空檔 400、限流 429；以 `unittest.mock` 假裝 pipeline，**未裝 flask 或 flask_socketio 時由 `inference/tests/conftest.py` 的 `collect_ignore_glob` 整檔排除**（本機未裝兩者時實測 8 passed；CI 的 inference job 兩者都裝，因此該處為 13 passed） |
| `.github/workflows/ci.yml` | job `core`：只裝 `pytest`，跑 `python -m compileall -q .` + 倉根 `pytest` + `python tools/zh_variant_scan.py`（繁體字形閘門，掃全倉文字檔，命中簡體專用字形即 exit 1；不裝 torch）。job `inference`：裝 CPU 版 torch 與 `pytest numpy pillow requests flask flask-socketio` 後，在 `inference/` 目錄跑 `pytest`（含 `test_webapp.py` 5 項，走 threading 退回模式） |

實測基準（綁定 Python 3.12.10、在不含資料與權重的公開發布樹上）：倉根 `pytest` → **10 passed**；`cd inference && pytest` → **8 passed**。兩個 smoke suite 都只做檔案層檢查（讀 JSON、讀原始檔字串、`ast.parse`），**不會 import 任何模型程式**，這是它們能在無 torch 環境通過的原因；真正的推論與評估路徑只有在你裝好 `inference/infer/requirements.txt` 並放入權重之後才會被觸及。

`pytest.ini`（倉根）用 `testpaths = tests` 把收集範圍限制在訓練端，避免與 `inference/tests/` 下的同名 `test_smoke.py` 發生 rootdir import 衝突；`pythonpath = src .` 讓 `src/` 裡的套件可被直接 import。`inference/pytest.ini` 同樣只收 `tests`。

## 7. 已知缺口 / Known Gaps（重現前必讀）

**可以先重現的**（倉內有完整協定與腳本）：資料取得與校驗、copy-paste 再平衡、COCO 轉換與 `file_name` 修復、RF-DETR 三階段接力訓練、pycocotools 單權重評估、三種子 CI 實驗、conf 掃描與逐類 PR、WebAPP 展示。

以下是**倉內沒有東西**的部分。少了這些交代，第 4 節的指令看起來會比實際上更能證明事情。

1. **`eval_results.json`（逐筆評估產物）不在倉內**：`docs/results.md` 第 1 節的 0.5397 由 `inference/infer/class_names.json` 的彙總欄位支持，產生它的協定由 `inference/infer/eval_val.py` 完整定義、可重跑；但當時那一份含逐影像 IoU 的輸出檔沒有隨倉發布（`inference/infer/README.md` 與 `inference/infer/CHECKPOINT.md` 的檔案清單仍列著它，屬舊文案）。因此 0.5397 是**半驗證**：有彙總數字與可重跑的評估器，**沒有**可逐筆對照的原始輸出。要完整驗證，就得照第 4 節自己跑一次並比對你自己的 `eval_results.json`。
2. **YOLO26x 0.4896 內部基線沒有任何產物**：對應的 `runs/detect/**/results.csv` 已於專案收尾時刪除，`weights/yolo26x.pt` 也不進倉（見 `.gitignore` 與 `docs/results.md` 5）。該數字屬 **C 級作者紀錄**，公開文件不得把它當成已驗證的對照基準，也不得由它衍生出任何「相對進步幅度」的敘述——`inference/infer/class_names.json` 內那欄 YOLO26x 對照已由推論端自行撤回（`inference/infer/class_names.json` → `vs_yolo26x_baseline`）。
3. **早期被封存的實驗同樣沒有產物**：`docs/notes/02-archived-directions.md` 逐條列了 **13 項**初步測試（NWD、WIoU v3、MPDIoU、SupCon、768 + P2、知識蒸餾、VFL、SAHI、D-FINE-S、5-fold WBF、DINOv3 LTDETR，以及兩項 RF-DETR 尺寸／解析度探測）。`docs/results.md` 4.3 的表格呈現在其中的 11 項（兩項 RF-DETR 早期探測已折進成功主線）。兩者都只有作者自評的數字，**實作在倉、結果不在倉**，且該檔自註「conclusions were premature, not definitively failed」——引用時要連這個限定一起引用，不可寫成「已證明無效」。
4. **逐 epoch 曲線屬作者紀錄**：`docs/results.md` 4.1／4.2 的表格（含 0.5411 峰值與 v10／v11b／v12 三個單變數探索）出自訓練迴路的 `metrics.csv`，該檔依 `.gitignore` 不在倉內；同一份 CSV 的 v11a 副本掛在 HF 倉，可拿來核對，但它不是端到端重評的替代品。
5. **多種子的 `std = 0` 不是模型穩定性**：`eval_ci.py` 固定的是**評估端**的種子與 `cudnn.deterministic`，同一支權重跑三次自然同值，CI 因此收斂到 0。訓練端**沒有**固定種子，也沒有跨種子重訓，所以本倉無法給出 mAP 的訓練層級置信區間；EMA 在 ep8–ep10 於 0.5395–0.5411 之間振盪，與該配方聲稱的增益同量級。
6. **中間權重與 v9 起點不可複核**：第 3.1 節的接力起點（v1／v8／v9 的 EMA 檔）都不發布，代表 v11a 的訓練起點本身無法被外部逐段對照。
7. **無 test split、無跨資料集驗證**：DsPCBSD+ 只有 train/val，而 checkpoint 是在同一份 val 上挑的（`docs/results.md` 6）。重現時請把這條算進誤差，而不是當成 bug。
8. **對照組要另裝外部依賴**：`src/training/train_dfine.py` 需要 D-FINE 套件與 `ustc-community/dfine-small-coco` 權重、`train_dinov3_pcb.py`／`train_dinov3_pcb_v2.py` 需要 LightlyTrain，兩者在 `requirements.txt` 中都**沒有**列；`src/training/train.py` 的預設模型是 `weights/yolo26x.pt`，該檔不進倉，且「YOLO26x」這個模型名稱未見公開發表文獻（`docs/results.md` 5）。
9. **論文圖表未隨倉發布**：`src/visualization/regen_figures_v10.py` 可重產，但需要你自己的 `runs/` 產物與 `matplotlib`；它內部有一批手打常數，繪出的部分趨勢與 `class_names.json` 的實測值相反，`docs/results.md` 4.3 與該檔對照後再引用。公開發布檔案不嵌入任何本倉不存在的圖片路徑。


## 8. 故障排查 / Troubleshooting（實測踩坑）

| 症狀 | 真因 | 處置 |
|---|---|---|
| 驗證階段 `FileNotFoundError: .../valid/0014089.jpg`（偶爾被誤判成「COCOeval 在 Windows 死鎖」） | ann json 的 `file_name` 缺 `images/` 前綴（見 2.2） | 跑 `src/fix_ann_filenames.py` |
| `--resume last.ckpt` 時 bf16 + fused AdamW 發生 dtype 不相容而中斷 | `last.ckpt` 含 optimizer／scheduler 狀態，與 mixed-precision fused optimizer 的路徑不相容 | 改用 `checkpoint_best_ema.pth`（純權重）；此即本倉所有續訓一律用 EMA 檔的原因 |
| 訓練開始即因 rich 進度條在 cp950 環境崩潰 | Windows 簡體／正體中文主控台的編碼問題 | `train_rfdetr.py` 預設 `progress_bar="tqdm"`（勿改回 rich） |
| TensorBoard callback 讓訓練卡住 | 當時環境的 callback 問題 | `train_rfdetr.py` 以 `tensorboard=False` 關掉，改讀 `metrics.csv` |
| 輸出中文亂碼 | 主控台預設非 UTF-8 | `sys.stdout.reconfigure(encoding="utf-8")`（多數腳本已內建） |
| 推論結果與本倉指標差很多 | 用了 `--conf 0.3` 之外的閾值、或拿 Ultralytics val 的 mAP 與 pycocotools 重評互比 | 評估統一用 `inference/infer/eval_val.py`；閾值只用於展示端 |
| GPU 使用率 0% 但程序還在 | 多數是上述 FileNotFoundError 或 COCOeval 於第一輪彙總，並非真死鎖 | 先看 log 最後一行與 `metrics.csv` 是否新增列，再判斷（`src/watchdog_rfdetr.py` 即此思路：輪詢 epoch 數 + log 新舊度） |

`src/watchdog_rfdetr.py` 現以環境變數指定監控目標（`PCBDIR` 專案根、`PCBRUN` run 名、`PCBPID` 訓練 PID、`PCBEPOCHS` 目標 epoch）；未給 `PCBPID` 時會跳過 PID 存活檢查，只依 epoch 數與 log 新舊度判斷。

---

## English summary

Reproduction is documented at the level of exact flags, because every default cited here is read back out of the corresponding `argparse` block. The path is: (1) create a 3.12 environment and install `requirements.txt` for training or the pinned `inference/infer/requirements.txt` for deployment — the pins exist because rfdetr 1.8.x → 2.x historically broke `predict()`'s return shape and the class-head reload; (2) download DsPCBSD+ from Figshare and check it against the recorded size/MD5 in `docs/dataset-sources.md` (the data is CC BY 4.0 and is deliberately not vendored); (3) run `src/data/augment.py` with the documented copy-paste settings — note that `write_merged_yaml()` intentionally points `val` at the **original** images so all numbers stay comparable, and the run grows train from 8,208 to 11,972 while val stays 2,051; (4) convert to Roboflow-COCO (`train_rfdetr.py --out-dataset-dir` or `src/data/yolo2coco.py`) and then **always** run `src/fix_ann_filenames.py`, because line 83 of `train_rfdetr.py` still emits a bare basename while rfdetr's `build_roboflow_from_coco()` anchors `img_folder` at `{split}/`, which surfaces as a misleading `FileNotFoundError` during validation; (5) train the three-stage relay with `--model RFDETRLarge --resolution 640 --batch 4 --grad-accum 4` and cumulative `--epochs 3 / 7 / 11` at lr 1e-4 → 1e-4 → 5e-5, always resuming from `checkpoint_best_ema.pth` rather than `last.ckpt`, since the latter carries optimizer state that collides with the bf16 fused-Adam path (748 steps per epoch = 11,972 training images over an effective batch of 16; outputs land under `runs/rfdetr/<name>/`, not `results/`); (6) evaluate from **inside `inference/infer/`** with `python eval_val.py --val-dir <path>` at `--conf 0.001`, then `python eval_ci.py --seeds 0 1 2` for the Student-t interval — the `--val-dir` argparse default points outside the repository at a sibling folder name, so it must always be given explicitly, and invoking the same scripts as `python -m infer.eval_val` from `inference/` fails because `import infer` then resolves to the near-empty package instead of the module; (7) run inference with `python infer.py --input <dir>` (`--output` is a JSON file path, `--annotated-dir` is the image directory, and the `--nms-iou` flag is a documented no-op) or through `python -m webapp.app`, whose listener address and port are hard-coded to loopback. Section 7 is the explicit gap list: the per-image `eval_results.json` behind 0.5397 is **not** in the bundle, so that figure is only semi-verified (aggregate JSON plus a re-runnable evaluator, no per-image dump); the internal YOLO26x 0.4896 baseline has no shipped artifact at all and must never be presented as verified; the 13 archived early experiments in `docs/notes/02-archived-directions.md` (11 of which appear in the `docs/results.md` 4.3 table) are likewise implementations without results; intermediate checkpoints were never published; the k=3 zero standard deviation measures inference determinism, not model stability; and the archived branches need external dependencies that `requirements.txt` does not list. Section 8 is the honest debugging table — the "Windows COCOeval deadlock" that cost several runs was a dataset path bug, not an OS bug.
