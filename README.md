# BoardEye — 九類 PCB 表面缺陷偵測（工業檢測研究用途）

[![CI](https://github.com/NextBai/boardeye/actions/workflows/ci.yml/badge.svg)](https://github.com/NextBai/boardeye/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Python 3.12](https://img.shields.io/badge/python-3.12-blue.svg)](https://www.python.org/downloads/)
[![Model](https://img.shields.io/badge/🤗-model-yellow)](https://huggingface.co/LawrenceBai/boardeye)
[![Live demo](https://img.shields.io/badge/HF%20Space-live__demo-brightgreen)](https://huggingface.co/spaces/LawrenceBai/boardeye-demo)
[![Results board](https://img.shields.io/badge/HF%20Space-results__board-orange)](https://huggingface.co/spaces/LawrenceBai/boardeye-results)

> **用途聲明**：本倉為**工業檢測研究用途**的學術成果展示，不是商用 AOI（自動光學檢測）方案，也**不構成**任何「無誤報／可直接上線」的保證。
>
> **零安裝速覽**：主指標、逐類 AP、類別頻率反差、天花板確認與 11 條封存路徑整理成中英可切換的純靜態結果板，託管在 Hugging Face 的免費 **Static** Space（Gradio／Docker Space 的免費 CPU 額度需要 PRO，故選擇零依賴的靜態方案）：https://huggingface.co/spaces/LawrenceBai/boardeye-results。
>
> **線上互動 Demo（推論跑在訪客瀏覽器）**：https://huggingface.co/spaces/LawrenceBai/boardeye-demo —同一份權重匯出成 ONNX，用 onnxruntime-web 在使用者自己的裝置上推論（WebGPU 優先、WASM 退回），**影像不上傳**、沒有佇列與伺服器成本。首次載入會抓 121.6 MB 權重並存入瀏覽器快取，之後進頁實測 4.4 秒就緒；線上實測冷啟動到就緒 14.3 秒、單張 2.7–5.0 秒，五張範例的框數與本機 PyTorch 基準逐張相同。要用 GPU、跑批次或改程式，請用本倉 `demo/` 的 Python（Gradio）版。

## 1. 摘要 / Abstract

PCB 產線的外觀缺陷檢測長期依賴人工判讀或需後處理 NMS 的偵測器，而在 226 × 226 的小型工業影像上，缺陷常少於 20 像素、類別落差達 5.5 倍（驗證集每類 169–929 個框，來源：`docs/results.md` 2），讓一般偵測器難以兼顧召回率與定位精度。本倉把 **RF-DETR-Large**（DINOv2 ViT-L 骨幹＋LW-DETR 編解碼器、訓練 640 × 640／釋出權重推理 704 × 704、端到端免 NMS）在公開資料集 **DsPCBSD+** 上做三階段接力微調（v8 → v9 → v11a，共 10 個有效 epoch），以 pycocotools 在 **2,051 張驗證影像／4,092 個 GT 框**上重評得到 **mAP@0.5:0.95 = 0.5397、mAP@0.5 = 0.8677**（來源：`inference/infer/class_names.json`），並附上封存替代路徑清單（13 項初步測試，其中 11 項列表於 `docs/results.md` 4.3）與天花板判定，讓讀者看到完整決策過程而不只是最好的一個數字。

## 2. 重點成果 / Key Results

- **達成 9 類端到端偵測**：以 pycocotools 協定（IoU 0.50:0.95、`maxDets=100`、9 類）量得 mAP@0.5:0.95 = 0.5397、mAP@0.5 = 0.8677、mAP@0.75 = 0.5710，樣本為 DsPCBSD+ val 的 2,051 張影像與 4,092 個 GT 框（來源：`inference/infer/class_names.json`、協定定義於 `inference/infer/eval_val.py`）。
- **守住小缺陷能力**：AP_small = 0.4563、AP_medium = 0.6012、AP_large = 0.7386，小目標與大目標差距 0.2823，等於量化了「226 × 226、sub-20px 缺陷」這個難度的實際代價（來源：`inference/infer/class_names.json`）。
- **確認推論決定性**： seeds 0/1/2 在 `cudnn.deterministic=True` 下三次重評的 std = 0、95% CI 收斂為 0（t 臨界值 4.303），代表「釋出權重＋推論端」完全可重複，而非僥倖的一次結果（來源：`inference/infer/class_names.json` → `multi_seed`、`inference/infer/eval_ci.py`）。
- **量化誤檢／漏檢傾向**：在 500 張 val 子集、conf = 0.3 的部署導向評估中，漏檢 245 件對誤檢 103 件（FN:FP ≈ 2.38:1），整體 Recall 0.757／Precision 0.881／F1 0.814——此模型目前**偏漏檢**，與「小目標 AP 偏低」互相印證（作者記錄、未經獨立複評；來源：`inference/infer/eval_500.py`、彙總見 `docs/results.md` 3.1）。
- **公開完整失敗目錄**：`docs/notes/02-archived-directions.md` 逐條記錄 **13 項初步測試**（NWD、WIoU v3、MPDIoU、SupCon、768 解析度＋P2 頭、知識蒸餾、Varifocal Loss、SAHI、D-FINE-S、5-fold WBF ensemble、DINOv3 LTDETR，以及 RF-DETR-Small @ ep0 與 RF-DETR-Large @ 512 兩項早期探測），其中 **11 項**列表於 `docs/results.md` 4.3（兩項 RF-DETR 探測已折進成功主線，不重複計入）。全部實作都留在倉內並附初步結果與封存原因（來源：`docs/notes/02-archived-directions.md`、`docs/results.md` 4.3、`src/` 對應腳本）；多數未跑至收斂，**不得引用為「已證明無效」的定論**。至於 `src/evaluation/eval_embedding_leakage.py`，那是量化訓練／驗證近重複的天花板診斷，屬第 4.3 節之外的獨立工具，不計入封存路徑。

## 3. 架構圖 / Architecture

```mermaid
flowchart LR
  A["DsPCBSD+ 原始資料<br/>raw dataset（226×226, 9 類）<br/>不隨倉發布 not shipped"]
  B["augment.py<br/>copy-paste 再平衡 rebalance"]
  C["yolo2coco.py / fix_ann_filenames.py<br/>轉 Roboflow-COCO convert"]
  D["train_rfdetr.py<br/>RF-DETR-Large 三階段接力 3-stage relay"]
  E["checkpoint_best_ema.pth<br/>EMA 權重 weights（HF 下載）"]
  F["eval_val.py + eval_ci.py<br/>pycocotools 重評 + 三種子 CI"]
  G["infer.py<br/>免 NMS 推論 NMS-free inference"]
  H["predictions.json + annotated/*.png<br/>COCO 結果 + 標註圖"]
  I["webapp/app.py<br/>本機展示工作台 local demo"]

  A --> B --> C --> D --> E
  C -.-> F
  E --> F
  E --> G --> H
  E --> I
```

三個設計決定值得先知道（細節見 [`docs/architecture.md`](docs/architecture.md)）：

1. **免 NMS**：RF-DETR 以二分圖 one-to-one 匹配直接輸出最終框，推論路徑中沒有任何 IoU 抑制程式碼。
2. **驗證集只做原始資料**：`src/data/augment.py` 的合成增補只進入 `train`，`val` 永遠指回原始 2,051 張，否則所有 mAP 都失去可比性。
3. **訓練端與推論端依賴分離**：核心測試不需要 torch 即可執行，讓 CI 在免費 runner 上跑有意義的檢查。

## 4. 結果表 / Results

評估協定：DsPCBSD+ **val split**、**2,051 張影像／4,092 個 GT 框**、pycocotools `COCOeval`、IoU 0.50:0.95（步距 0.05）、9 類、`maxDets=100`、偵測閾值 `--conf 0.001`。來源：`inference/infer/class_names.json`。

| 類別代碼 | 缺陷（本倉 `class_descriptions`） | val GT 框數 | AP@0.5:0.95 | AP@0.5 |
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
| **總體 mAP** | — | **4,092** | **0.5397** | **0.8677** |

補充指標（同一協定）：mAP@0.75 = 0.5710、AP_small = 0.4563、AP_medium = 0.6012、AP_large = 0.7386、AR@1 = 0.4321、AR@10 = 0.6589、AR@100 = 0.6895。

*逐類均值與整體 mAP 相差約 1e-3（0.5393／0.8670 vs 0.5397／0.8677），原因是 `eval_val.py` 以 `arr[arr > -1]` 過濾 pycocotools 的 −1 佔位值，細節見 [`docs/results.md`](docs/results.md) 第 2 節。*

**對照參考（非受控基準）**：上游論文在同 split、不同輸入解析度下回報 Co-DETR 0.492、YOLOv6-L6 0.514，因此 0.5397 高於兩者屬**方向性比較**（來源：`docs/dataset-sources.md` 第 2 節）。

完整消融、訓練脈絡、誤差分析與可信度界線：[`docs/results.md`](docs/results.md)。

## 5. 快速開始 / Quick Start

### 5.1 安裝依賴

```bash
git clone https://github.com/NextBai/boardeye.git
cd boardeye
python -m venv .venv && . .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt                   # 訓練端（寬鬆版本）
pip install -r inference/infer/requirements.txt   # 推論端（釘死版本，部署用這一份）
```

### 5.2 取得權重（Hugging Face CLI 一行）

```bash
huggingface-cli download LawrenceBai/boardeye checkpoint_best_ema.pth --local-dir inference/infer
```

### 5.3 執行推論與測試

```bash
cd inference
python -m infer.infer --weights infer/checkpoint_best_ema.pth --input path/to/images/ --conf 0.3 --device cpu --dtype fp32 --output predictions.json --annotated-dir annotated
python -m webapp.app          # 本機展示工作台 → http://127.0.0.1:5000（只綁定 loopback）
pytest                        # 推論端：本機 8 passed（未裝 flask／flask-socketio 時 test_webapp.py 整檔跳過）；CI 兩者齊備 → 13 passed
cd .. && pytest               # 倉根：14 passed（torch-free，含 demo 範例圖完整性與 URL 白名單閘門）
cd demo && pip install -r requirements.txt && python app.py   # Python／Gradio 互動版 → http://127.0.0.1:7860
```

從零訓練與評估的逐指令流程（含資料下載、再平衡、COCO 轉換、三階段接力、pycocotools 重評）見 [`docs/reproduction.md`](docs/reproduction.md)。

## 6. 測試與 CI / Testing & CI

實測環境：Python 3.12.10，且**公開發布樹不含資料與權重**。

| 位置 | 指令 | 實測結果 | 涵蓋範圍 |
|---|---|---|---|
| 倉根（訓練端） | `pytest` | **14 passed** | `tests/test_smoke.py` 9 項＋`tests/test_url_allowlist.py` 1 項＋`tests/test_demo_examples.py` 4 項：9 類清單與順序、類別說明齊全、關鍵腳本具備 CLI 引數、全部 `.py` 通過 `ast.parse`、無 Coding Agent 檔、倉內 GitHub／Hugging Face 連結只走白名單（掃 `.md`／`.py`／`.html`／`.js`／`.json`／`.yml`／`.yaml`／`.css`）、`demo/` 五張範例圖確實入倉且 SHA-256 對得上 `provenance.json` |
| `inference/`（推論端） | `cd inference && pytest` | **8 passed**（本機）／**13 passed**（CI） | `inference/tests/test_smoke.py` 8 項（含「無硬編碼本機使用者目錄」檢查）；`test_webapp.py` 另有 5 項，`flask` 或 `flask_socketio` 缺一即整檔跳過 |
| 全域 | `python -m compileall -q .` | **exit 0** | 所有 Python 檔案可編譯 |
| 全域 | `python tools/zh_variant_scan.py` | **[OK] 未發現簡體字形** | 全倉文字檔逐碼位比對簡體專用字形（`.md`／`.py`／`.mmd`／`.yml`／`.json`／無副檔名的 `.gitignore`、`LICENSE`） |

兩條 GitHub Actions job（定義於 `.github/workflows/ci.yml`）：

| Job | 名稱 | 依賴 | 內容 |
|---|---|---|---|
| `core` | 核心測試（torch-free） | 只有 `pytest` | `compileall` → 倉根 `pytest` → `tools/zh_variant_scan.py` 繁體字形閘門 |
| `inference` | 推論端測試（CPU） | CPU 版 torch、numpy、pillow、requests、flask、flask-socketio | `cd inference && pytest`（含 `test_webapp.py` 5 項） |

**跳過條件**：`inference/tests/conftest.py` 在偵測不到 `flask` 或 `flask_socketio` 任一者時以 `collect_ignore_glob` 整檔略過 `test_webapp.py`；CI 的 inference job 兩者都裝，故該 5 項在 CI 實際執行，本機若只裝核心依賴會少這 5 項。也因此，涉及真實模型前向的測試只會在**同時具備 torch 與權重**的環境執行；在本公開發布樹上（無資料、無權重）部分推論測試不會被實際觸及，上面的 passed 數字是該樹上能被執行的全部測試。

## 7. 資料授權 / Data Licensing

本倉**不含**任何原始影像、標註檔或模型權重（見 `.gitignore`）；資料需自行向上游取得。DsPCBSD+ 由 Lv (2024) 發布於 Figshare，授權為 **CC BY 4.0**（可再散布與改作，但**必須署名**），程式碼則為 MIT——兩套授權不可混為一談。取得步驟、校驗碼、不隨倉發布的四項理由、以及倉內負責資料前處理的腳本清單，見 [`docs/dataset-sources.md`](docs/dataset-sources.md)。

## 8. 限制與免責 / Limitations & Disclaimer

1. **僅研究用途，不保證商用或無誤報**：本倉未做產線驗證、未通過任何業界認證，也未針對成本敏感的 AOI 工作點做風險評估；`docs/results.md` 3.1 顯示目前模型**偏漏檢**（FN:FP ≈ 2.38:1），直接上線會漏掉缺陷。
2. **評估協定的界線**：所有數字都來自**單一 val split**（無獨立 test set），且 RF-DETR 的 `ModelCheckpoint` 以該 val 上的 `ema_mAP_50_95` 挑選 checkpoint，因此 0.5397 帶有輕微的選點樂觀偏誤；資料集為單一上游來源，無法證明跨廠牌、跨光源的泛化能力。
3. **指標 grade 差異**：pycocotools 重評數字（第 4 節）屬 A 級可複現證據；逐 epoch 訓練紀錄、500 張子集的 TP／FP／FN、11 條封存路徑屬 **C 級作者記錄（未經獨立複評）**，相關 `metrics.csv` 與 `runs/` 依 `.gitignore` 未隨倉發布，引用時請分級看待。
4. **多種子的正確解讀**：std = 0 代表「同機、同版本、決定性開啟」下的權重＋推論可重複，**不等於**跨硬體／跨 cuDNN 版本的可重複性，也不代表精度不確定性為零。
5. **可重現性邊界**：中繼權重（v8／v9 的 `checkpoint_best_ema.pth`）未發布，D-FINE 與 DINOv3 LTDETR 需自行安裝外部依賴，`src/training/train_rfdetr.py` 的 `yolo_to_coco_dataset()` 仍需搭配 `src/fix_ann_filenames.py` 才能正常載入驗證集（見 [`docs/reproduction.md`](docs/reproduction.md) 第 7 節）。
6. **類別定義落差**：`class_names.json` 的英文說明與上游論文的類別定義並不完全一致（尤其 MB／HB 與 BMFO），本倉保留原始欄位不改動以免影響既有輸出，並在 README 與文件中**僅使用代碼**（見 `docs/dataset-sources.md` 第 6 節）。

## 9. 倉庫結構 / Repository Layout

```
boardeye/
├── src/                     # 訓練端：資料、訓練、評估、損失、視覺化
│   ├── data/                # augment.py / yolo2coco.py / make_kfold.py / compare_runs.py
│   ├── training/            # train_rfdetr.py（最終配方）＋ 4 條封存路徑
│   ├── losses/              # NWD / WIoU / MPDIoU / VFL / SupCon
│   ├── evaluation/          # per-class AP、recall–FP、SAHI、WBF、embedding 外洩
│   ├── visualization/       # regen_figures_v10.py
│   ├── fix_ann_filenames.py # COCO file_name 前綴修復（必做步驟）
│   ├── parse_metrics.py     # metrics.csv → 精簡 epoch 表
│   └── watchdog_rfdetr.py   # 長訓練守護者
├── inference/               # 推論交付物：infer/（CLI＋評估協定＋500 圖部署評估）與 webapp/（本機展示）
├── demo/                    # Python／Gradio 互動推論版（本機執行）＋ 五張可追溯範例圖
├── tests/                   # 倉根 torch-free 測試（14 項）
├── docs/                    # architecture / results / reproduction / dataset-sources
├── .github/workflows/ci.yml # 兩條 job：core（torch-free）＋ inference（CPU）
├── Dockerfile               # 訓練端映像（CUDA 12.8 / Python 3.12）
└── requirements.txt         # 訓練端依賴；推論端釘死版本在 inference/infer/requirements.txt
```

## 10. 引用與授權 / Citation & License

引用程式碼時，請使用 [BoardEye v1.0.0 軟體典藏](https://doi.org/10.5281/zenodo.25675514)（Tung-Chu Bai、Sheng-Cheng Yeh）。典藏不含資料集、預測結果、權重、圖表或第三方函式庫。研究方法與實驗結果請引用[論文](https://doi.org/10.31224/7855)。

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

同時請引用並署名上游資料集（CC BY 4.0 的義務）：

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

同時請引用上游偵測器（訓練與評估所用版本 `rfdetr` 1.8.3 **屬作者紀錄**：倉內唯一機讀的版本依據是推論端 `inference/infer/requirements.txt` 的釘死版本 `rfdetr==1.8.3`，訓練端 `requirements.txt` 僅設 `>=1.8.0` 下限，隨附的 `training_config.json` 不含任何套件版本欄位；權重起點為 `Roboflow/rf-detr-large`）：

```bibtex
@article{robinson2025rfdetr,
  title   = {RF-DETR: Neural Architecture Search for Real-Time Detection Transformers},
  author  = {Robinson, Isaac and Robicheaux, Peter and Popov, Matvei and Ramanan, Deva and Peri, Neehar},
  journal = {arXiv preprint arXiv:2511.09554},
  year    = {2025},
  note    = {ICLR 2026 接收；上游模型與套件為 Apache-2.0}
}
```

**作者角色說明**：本倉是電機／資訊領域團隊課程專題的模型端產出。作者負責的範圍是模型選型、三階段訓練接力、評估協定與配套工具，倉內記錄也僅限於這一部分；專題的其他部分由其他組員完成，本倉不描述、也不代為宣稱。上游資料集與上游基準（Co-DETR、YOLOv6-L6）屬 Lv et al. (2024) 的工作，上游偵測器 RF-DETR 屬 Robinson et al. (2025)／Roboflow 的工作，本倉僅使用與引用、未參與其開發。本倉不宣稱任何競賽或獲獎結果。開發期間使用的部分內部準備工具刻意不納入公開倉。

**授權**：程式碼採用 [MIT License](LICENSE)；資料與權重各自受上游條款約束（見 `docs/dataset-sources.md`）。

作者／維護者：NextBai（GitHub）· [nextbai.github.io](https://nextbai.github.io) · 問題回報請用 [GitHub Issues](https://github.com/NextBai/boardeye/issues)（本倉不列 Email）。

---

**English version**: [README.en.md](README.en.md)
