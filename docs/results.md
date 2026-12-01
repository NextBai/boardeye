# 評估結果與可信度界線 / Results, Error Analysis & Confidence Bounds

> 工業檢測研究用途。本頁所有數字都標明出處與等級；**只有 A 級數字可直接引用**。

## 0. 證據分級 / Evidence Classes

| 等級 | 定義 | 引用方式 |
|---|---|---|
| **A** | 數值與其產生規則**同時存在於本公開發布樹**（JSON 記錄 + 產生它的腳本） | 可直接引用，附檔名 |
| **B** | 評估**協定**由本倉程式碼定義（可重跑），但數值留存於未隨倉發布的日誌／輸出檔 | 引用時寫「協定可重現、數值為作者紀錄」 |
| **C** | 只有作者自評、本倉無法驗證亦無留檔 | 一律寫「作者紀錄（未經獨立複評）」，禁用肯定語氣 |

本倉唯一 A 級指標來源為 `inference/infer/class_names.json`（多 Seeds pycocotools 重評）與 `inference/infer/class_names.json`（訓練迴路 EMA 紀錄）。`results/`、`runs/`、`eval_results*.json`、訓練 `metrics.csv` 均已由 `.gitignore` 排除，**不在倉內**。

---

## 1. 主指標 / Headline Metrics（A 級）

來源：`inference/infer/class_names.json` → `sota_metrics`；評估器與協定來源：`inference/infer/eval_val.py`、`inference/infer/eval_ci.py`。

| 指標 | 數值 | 評估協定 |
|---|---|---|
| mAP@0.5:0.95 | **0.5397** | COCOeval `iouType=bbox`，IoU 0.50→0.95 間距 0.05，9 類平均，maxDets=100 |
| mAP@0.5 | 0.8677 | 同上，IoU=0.50 單點 |
| mAP@0.75 | 0.5710 | 同上，IoU=0.75 單點 |
| AP_small / medium / large | 0.4563 / 0.6012 / 0.7386 | COCO 面積分級：<32²、32²–96²、>96² |
| AR@max1 / @10 / @100 | 0.4321 / 0.6589 / 0.6895 | 同 IoU 區間的平均召回 |
| 評估樣本 | DsPCBSD+ **val** split，**2,051 張影像、4,092 個 GT bbox** | `sota_metrics.evaluated_on`；可由 `eval_val.py` 的 `num_val_images`／`num_val_annotations` 重算 |
| 解析度 | 訓練 640 × 640／推理 704 × 704（原圖 226 × 226） | `class_names.json` 的 `input_resolution: 640` 是**訓練**解析度（`--resolution 640`，見 `docs/reproduction.md` 3）；評估與推論都經 `RFDETRLarge(pretrain_weights=…)` 且不帶 `resolution` 覆寫，故實跑在 L 預設的 704 × 704——匯出 ONNX 的靜態輸入 `[1,3,704,704]` 與瀏覽器端逐框一致（平均 IoU 1.0）為旁證 |
| 抽樣閾值 | `--conf 0.001`（讓 COCO AP 自行排序截斷） | `inference/infer/eval_val.py` argparse 預設 |
| 推理精度／批次 | FP16、batch 16 | `eval_val.py` 的 `--dtype`／`--batch-size` 預設 |
| **NMS** | **未套用**（詳見第 6 節） | RF-DETR 為 one-to-one set prediction，端到端免 NMS |

### 多種子穩定性（A 級）

| 項目 | 內容 |
|---|---|
| Seeds | 0, 1, 2（`eval_ci.py` 預設） |
| `torch.backends.cudnn.deterministic` | True；`benchmark` = False |
| mAP@0.5:0.95 | mean 0.5397, std 0.0, CI95 0.0 |
| mAP@0.5 | mean 0.8677, std 0.0, CI95 0.0 |
| Student-t 臨界值（df=2, 95%） | 4.303 |
| 正確解讀 | **固定 checkpoint + 固定權重下的推理是可完全重現的**（CI 收斂至 0），這不是「準確度可信賴」的意思；它不排除**訓練隨機性**（不同 seed 重訓會得到不同模型）。 |

## 2. Per-class AP / 逐類結果

來源：`inference/infer/class_names.json` → `per_class_AP_at_0.5_0.95`、`per_class_AP_at_0.5`。
GT support 欄為**作者紀錄（C→B 級）**：由 `data/coco_rfdetr/DsPCBSD+_coco_rfdetr/valid/_annotations.coco.json` 統計，該標註檔未隨倉發布；但 `eval_val.py` 會在下載資料後逐類打印 `class <id> (<name>): <n> GT instances`，且 9 類加總 4,092 與 A 級的 `evaluated_on` 字串完全吻合。

| 代碼 | AP@0.5:0.95 | AP@0.5 | 兩者差距 | val GT | GT 佔比 |
|---|---|---|---|---|---|
| HB | **0.8321** | 0.9770 | 0.1449 | 608 | 14.9% |
| SH | 0.5805 | 0.9283 | 0.3478 | 169 | 4.1% |
| OP | 0.5623 | 0.9087 | 0.3464 | 338 | 8.3% |
| SC | 0.5446 | 0.8440 | 0.2994 | 285 | 7.0% |
| CS | 0.5167 | 0.7769 | 0.2602 | 448 | 10.9% |
| BMFO | 0.5006 | 0.9004 | 0.3998 | 346 | 8.5% |
| CFO | 0.4868 | 0.7758 | 0.2890 | 423 | 10.3% |
| MB | 0.4276 | 0.8306 | 0.4030 | 546 | 13.3% |
| SP | **0.4025** | 0.8611 | **0.4586** | 929 | 22.7% |
| **9 類均值** | 0.5393 | 0.8670 | — | 4,092 | 100% |

逐類均值（0.5393 / 0.8670）與 `eval_val.py` 匯出的 `metrics.AP`／`AP50`（0.5397 / 0.8677）有 0.0004–0.0007 的差，原因在於 `eval_val.py` 取 per-class AP 時以 `arr[arr > -1]` 排除 COCOeval 對「無有效預測之 recall bin」填的 −1 佔位，而全域 `ev.stats` 由 COCOeval 自己平均。**差異在捨入等級，不影響結論**，但若你要逐字重現 0.5397，請直接取 `metrics.AP`。

### 兩項可直接讀取的結構性觀察

1. **類別頻率與 AP 呈反向**：實例最多的 SP（22.7%）AP@0.5:0.95 最低（0.4025），實例最少的 SH（4.1%）卻是第二高（0.5805）。若瓶頸是「稀有類樣本不足」，SH 應該最差 → 本資料集上的瓶頸**不是樣本量，而是框的精確定位與類間形態重疊**。
2. **AP@0.5 與 AP@0.5:0.95 的差距是主要損失來源**：9 類平均差距 0.3277（= 0.8670 − 0.5393；逐類差距取平均亦為 0.3277）。SP／MB／BMFO 的差距最大（0.4586／0.4030／0.3998），HB 最小（0.1449）。此模式與 `src/losses/iou_losses.py` docstring 記錄的 YOLO 基準時代觀察一致（該檔寫 SP/MB/BMFO「高 AP50、崩壞的 AP50-95」），代表換成 RF-DETR 後**定位精度問題延續存在**。

## 3. 誤檢／漏檢傾向 / False-Positive vs Miss Tendency

### 3.1 500 圖抽樣部署評估（B 級協定 + C 級數值）

協定由 `inference/infer/eval_500.py` 完全固定且可重跑：自 2,051 張 val 以 `SEED = 42` 抽 `N_SAMPLES = 500` 張，`CONFIDENCE = 0.3`，TP 判定 `IOU_THRESH = 0.5`。下列數值為**作者紀錄（未經獨立複評）**，其原始輸出 CSV 未隨倉發布。

| 類別 | GT | Pred | TP | FP | FN | Recall | Precision | F1 |
|---|---|---|---|---|---|---|---|---|
| HB | 188 | 180 | 175 | 5 | 13 | 0.931 | 0.972 | 0.951 |
| OP | 75 | 70 | 63 | 7 | 12 | 0.840 | 0.900 | 0.869 |
| SH | 43 | 38 | 35 | 3 | 8 | 0.814 | 0.921 | 0.864 |
| BMFO | 80 | 72 | 65 | 7 | 15 | 0.813 | 0.903 | 0.855 |
| MB | 138 | 115 | 100 | 15 | 38 | 0.725 | 0.870 | 0.791 |
| SP | 207 | 175 | 150 | 25 | 57 | 0.725 | 0.857 | 0.785 |
| SC | 71 | 51 | 47 | 4 | 24 | 0.662 | 0.922 | 0.771 |
| CFO | 97 | 77 | 62 | 15 | 35 | 0.639 | 0.805 | 0.713 |
| CS | 108 | 87 | 65 | 22 | 43 | 0.602 | 0.747 | 0.667 |
| **合計** | **1,007** | **865** | **762** | **103** | **245** | **0.757** | **0.881** | **0.814** |

**傾向結論**：

- **漏檢壓過誤檢**：FN 245 vs FP 103，比值 2.38:1；整體漏檢率 24.3%。在 conf=0.3 下，模型「少報但報了就大致是對」——Precision 0.881、且各類 Precision 全數落在 0.747–0.972，無某一類特別愛亂報。
- **漏檢集中在小尺寸與形態重疊類**：CS（0.602）、CFO（0.639）、SC（0.662）召回最低；作者以框尺寸分級歸因，指稱其中約 73% 的漏檢來自 sub-20 像素目標在 226×226 → 640×640 重採樣下的框量化誤差（**此比例為作者紀錄，本倉無留存腳本可重算**）。`inference/infer/class_names.json` 的 A 級 `AP_small = 0.4563` vs `AP_large = 0.7386`（相差 0.2823）獨立支持「小目標是瓶頸」的結論。
- **CS 同時是最低 Precision（0.747）與最低 Recall（0.602）**：代表 CS 不只是漏，還與其他類互誤（CS↔CFO↔SP 的銅面異物／殘銅形態重疊）。
- **抽樣一致性檢查**：500 圖子集的逐類 GT 佔比（SP 20.6%、HB 18.7%、MB 13.7%…）與第 2 節全 val 分佈（22.7%、14.9%、13.3%）方向一致，顯示該抽樣未偏離整體分佈——可作為「作者紀錄可信度中等」的支持證據，但不能取代全量重評。
- **conf 掃描的意外結果（作者紀錄，B 級協定）**：`inference/infer/eval_500.py` 的 grid 為 conf ∈ {0.1, 0.3, 0.5} × IoU ∈ {0.3, 0.5}。在 conf 0.10–0.50 之間 P/R/F1 幾乎不變，作者解讀為 RF-DETR 的輸出分數高度集中（多數保留框的 score 已高於 0.5）。若真如此，**conf 在此模型上不是有效的 Recall/FP 工作點旋鈕**，這削弱了「調 conf 就能滿足不同漏檢容忍度」的部署假設。要降低漏檢，需改的是模型／後處理，不是閾值。

### 3.2 專門的 Recall–FP 工具（協定在倉、產物不在倉）

`src/evaluation/eval_recall_fp.py` 實作 conf 0.01–0.90（間距 0.01）全域掃描，固定 IoU=0.5 匹配，輸出 `recall_fp_curve.csv`（欄位含 `miss_rate`、`fp_per_image`）與 `per_class_pr_curve.csv`，並自動回報 miss < 1% / 2% / 5% / 10% 是否可達。這是本倉留給下游生產評估的主要工具；其輸出目錄 `runs/detect/<name>/` 依 `.gitignore` 不隨倉發布。

## 4. 訓練脈絡與配方天花板（B／C 級）

### 4.1 三階段接力微調的逐 epoch 紀錄（C 級：作者紀錄）

來源為訓練迴路 `metrics.csv`（未隨倉發布），可透過本倉 `src/parse_metrics.py` 從 CSV 還原同格式表格。**EMA 欄是 RF-DETR 內部評估器對 EMA 權重副本的逐 epoch 值**，與第 1 節端到端 pycocotools 重評是兩件事。

| Epoch | Run | lr | mAP@0.5:0.95 | mAP@0.5 | EMA mAP@0.5:0.95 |
|---|---|---|---|---|---|
| 1 | v8 | 1e-4 | 0.4508 | 0.7637 | 0.4664 |
| 2 | v8 | 1e-4 | 0.4856 | 0.8106 | 0.5103 |
| 3 | v8 | 1e-4 | 0.4990 | 0.8270 | 0.5222 |
| 4 | v9 | 1e-4 | 0.5127 | 0.8468 | 0.5291 |
| 5 | v9 | 1e-4 | 0.5128 | 0.8396 | 0.5304 |
| 6 | v9 | 1e-4 | 0.5231 | 0.8519 | 0.5351 |
| 7 | v9 | 1e-4 | 0.5219 | 0.8495 | **0.5403** |
| 8 | v11a | 5e-5 | 0.5267 | 0.8544 | 0.5397 |
| 9 | v11a | 5e-5 | 0.5225 | 0.8478 | **0.5411** ← 本倉釋出的 checkpoint |
| 10 | v11a | 5e-5 | 0.5278 | 0.8503 | 0.5395 |

`inference/infer/class_names.json` 的 `sota_metrics.training_loop_record`（mAP@0.5:0.95_EMA 0.5411、mAP@0.5 0.8478、mAP@0.75 0.5353）即 ep9 該列的留存紀錄；同一檔的 `sota_metrics.headline` 已指向本倉主指標（0.5397／0.8677），避免兩份 JSON 各說一套。

**注意 0.5397 這個數字的雙重身分**：它同時是（i）上表 v11a **ep8 的訓練迴路 EMA 值**，與（ii）第 1 節 **pycocotools 端到端重評值**。兩者定義不同、數值巧合。本倉以（ii）為主指標，因為它的協定完全由倉內腳本定義（`eval_val.py`）、並由三種子實驗支持（`eval_ci.py`）。引用時請勿把兩者混寫。

### 4.2 天花板確認：單變數探索實驗（C 級：作者紀錄）

| 實驗 | 唯一變更 | 結果（EMA 峰值） | 結論 |
|---|---|---|---|
| v10 | 無（續跑 lr 1e-4） | 0.5410 / 0.5380 / 0.5392（ep8–10） | 持平，lr 1e-4 已過大 |
| v11b | 解析度 640 → 768 | 0.5410（ep10，僅跑 2 epoch） | EMA 無進步；mAP@0.5 升至 0.8577 但框精度未跟上 |
| v12 | lr 5e-5 → 2e-5 | 0.5380（ep10）、0.5362（ep11） | 低於有效學習率，fine-tune 邊際耗盡 |

三個單變數實驗均未能超越 v11a ep9 → 作者判定 **0.5411（訓練迴路 EMA 定義）為此配方的天花板**。此為「同配方、同資料、單變數」的內部結論，**不構成**對其他方法上限的主張。

### 4.3 被封存的 11 條路徑（C 級；且屬「初步測試」而非定論）

先前 11 條路徑未超越當時的 YOLO 基準。**重要澄清**：這些多數是未跑至收斂的初步測試，結論曾被提早下（原始紀錄明寫「premature, not definitively failed」）。實作全部留在倉內，可重測。

| # | 路徑 | 倉內實作 | 初步結果（作者紀錄） | 為何不能算定論 |
|---|---|---|---|---|
| 1 | NWD 框損失 | `src/losses/nwd_loss.py` | 未提升，以精度換極小召回 | 屬早期 ablation 脈絡，未在新配方重測 |
| 2 | WIoU v3 | `src/losses/iou_losses.py` | 22 epoch 部分訓練 mAP 0.42825 | 未跑至收斂（基準為 100 epoch） |
| 3 | MPDIoU | `src/losses/iou_losses.py` | 框更緊但 mAP 無增益 | 同上脈絡，可重測 |
| 4 | SupCon 輔助頭 | `src/losses/supcon_head.py`、`nwd_loss.py` | λ ∈ {0.05, 0.1, 0.2, 0.5} 未跨越 0.49 | grid 範圍窄、單次訓練 |
| 5 | 768 解析度 + P2 頭 | `src/training/train.py --imgsz` | mAP 崩至 0.22 | 崩潰可能源自 LR／warmup 不匹配而非解析度 |
| 6 | 知識蒸餾 | `src/training/train.py --distill-model` | Neck 層數錯位（4 vs 3 層）`IndexError` | **屬程式碼不相容，非架構否定** |
| 7 | Varifocal Loss | `src/losses/vfl_loss.py` | 10 epoch mAP 0.143（收斂慢） | 僅 10 epoch；100 epoch 版因 RAM OOM 未執行 |
| 8 | SAHI 切片推論 | `src/evaluation/eval_sahi.py` | slice=112、overlap=0.2 → 較基準 −23% | 226×226 對 112 切片確過小，但未試 slice 160–200 |
| 9 | D-FINE-S（9 類 re-init） | `src/training/train_dfine.py` | ep2 mAP 0.0009 即終止 | lr 2e-5 對 re-init 過高，未做 warmup 補償 |
| 10 | 5-fold WBF ensemble | `src/data/make_kfold.py`、`src/evaluation/eval_wbf_pycocotools.py` | 僅 2 模型融合 mAP 0.4778（−1.2%） | **模型多樣性不足**，非完整 5-fold；設計完成但未執行 |
| 11 | DINOv3 LTDETR | `src/training/train_dinov3_pcb.py`（NaN 版）、`train_dinov3_pcb_v2.py`（bf16-mixed 修正版） | 0.17.0 預設 fp16 下 step 100 NaN | **屬精度 bug 而非架構判定**；v2 修正版已入倉但作者未跑完 |

（第 12 條即成功的 RF-DETR-L 三階段接力，見 4.1。）

## 5. 內部基準數字 / The YOLO26x Internal Baseline（C 級，且刻意降權）

作者記錄的內部起點為 YOLO26x 100 epoch 訓練，mAP@0.5:0.95 = 0.4896（以 ultralytics 8.4.104 重量；較早交付紀錄為 0.48645，差異來自 ultralytics 版本）。

本倉**不再**把「+0.0515 / +10.5%」當作展示主軸，理由有三，且第一條有倉內證據：

1. `inference/infer/class_names.json` 的 `vs_yolo26x_baseline` 欄位本身就寫著：該對照「未留存」，因為 YOLO26x 並非可驗證的公開發表模型。
2. 對應的 `runs/detect/**/results.csv`（以及舊目錄名 `results/detect/**`）未隨倉發布（`.gitignore` 同時排除 `runs/` 與 `results/`），因此 0.4896 在本倉屬 **C 級**數字。
3. 上游論文已提供兩位公開可查的基準（Co-DETR 0.492、YOLOv6-L6 0.514，同 val split），引用它們比引用一個無法查證的內部數字更負責任 → 見 `docs/dataset-sources.md` 第 1 節。

因此 README 的成果敘述以**絕對值 + 逐類結構 + 誤檢漏檢傾向**為主，把「打敗內部基準」降為背景說明。

## 6. 協定層面的三個誠實聲明 / Three Protocol Caveats

1. **`--nms-iou` 實際上是 no-op**：`inference/infer/infer.py`、`inference/infer/infer.py` 都宣告了 `--nms-iou`（預設 0.7），`src/evaluation/eval_rfdetr_pth.py` 亦同，`inference/webapp/config_webapp.py` 也定義了 `NMS_IOU`，但**推論路徑只把 `threshold=conf` 傳給 `model.predict()`**，沒有任何一處套用 IoU 抑制。這是正確的行為（RF-DETR 以 one-to-one 匹配端到端輸出，不需 NMS），但參數留存會造成誤解。本倉選擇不刪（`inference/tests/test_smoke.py` 斷言 `--nms-iou` 存在），而在此明文說明：**本倉所有 mAP 均在「無 NMS」條件下取得。**
2. **評估只在 val split，無 test split、無跨資料集驗證**：上游 DsPCBSD+ 僅提供 train/val。本倉所有數字都是同一份 val 上的結果；訓練過程中曾以該 val 挑選 checkpoint（`ModelCheckpoint(monitor=ema_mAP_50_95)`），因此 **0.5397 帶有輕微的選擇偏倚**，不應解讀為對未知產線影像的期望值。
3. **訓練隨機性未量化**：多種子實驗（`eval_ci.py`）只測量**推理端**的可變性；本倉沒有 5 個獨立重訓 seed，故無法給出 mAP 的置信區間。作者觀察到 EMA 在 ep8–10 於 0.5395–0.5411 間振盪（±0.0008 等級），這提示「訓練層級的雜訊與聲稱的增益同量級」——引用 0.005 以內的差異時務必加此保留。

## 7. 重現所需的外部條件 / What Reproduction Requires

| 項目 | 值 | 來源 |
|---|---|---|
| GPU | NVIDIA RTX 5090（32 GB, Blackwell SM 120） | 作者訓練環境紀錄 |
| OS / Python | Windows 11 / Python 3.12 | 同上；CI 已改為 Ubuntu + 3.12（`.github/workflows/ci.yml`） |
| PyTorch / rfdetr / pycocotools | 2.11.0+cu128 / 1.8.3 / 2.0.7（此為**推論端鎖版**；訓練端實際版本屬作者紀錄，`training_config.json` 只記 run 身分而**無套件版本欄位**，訓練端依賴僅 `rfdetr>=1.8.0`） | `inference/infer/requirements.txt`（pin 版本，含升級警告）＋ 作者紀錄（C 級） |
| 有效 batch | 4 × grad_accum 4 = 16 | `src/training/train_rfdetr.py` argparse 預設 |
| 推理吞吐 | 作者紀錄約 214 img/s（RTX 5090, FP16, batch 16, 226×226） | `inference/infer/README.md`（C 級；無留存 benchmark 檔） |

## 8. 本頁數字的一手來源檔 / Source Files

| 來源檔（倉內相對路徑） | 等級 | 提供什麼 |
|---|---|---|
| `inference/infer/class_names.json` | A | 多種子 mAP、per-class AP、AP/AR 尺寸分級、評估樣本敘述 |
| `inference/infer/eval_val.py` | A（協定） | pycocotools 評估流程、conf 0.001、maxDets、per-class support 計算 |
| `inference/infer/eval_ci.py` | A（協定） | seeds 0/1/2、cudnn.deterministic、Student-t CI 公式 |
| `inference/infer/class_names.json` | A（紀錄） | 訓練迴路 EMA 0.5411 / mAP@0.5 0.8478 / mAP@0.75 0.5353 |
| `src/parse_metrics.py` | B | 從 `metrics.csv` 還原逐 epoch mAP/EMA 表格的欄位定義 |
| `inference/infer/eval_500.py` | B | 500 圖 P/R/F1、FP/FN 的抽樣 seed、conf、IoU 協定 |
| `src/evaluation/eval_recall_fp.py` | B | conf 0.01–0.90 掃描與 `miss_rate`／`fp_per_image` 輸出規格 |
| `src/losses/iou_losses.py` | B | 「高 AP50／低 AP50-95」定位瓶頸的早期觀察紀錄 |
| `src/evaluation/eval_embedding_leakage.py` | B | 洩漏量化協定（ResNet50 embedding、0.95／0.98 門檻） |
| `inference/infer/README.md` | C | 吞吐 214 img/s 等作者側運行紀錄 |

---

## English summary

All headline numbers come from a **single verifiable artifact shipped with this repository**: `inference/infer/class_names.json`, produced by `eval_val.py` (pycocotools `COCOeval`, IoU 0.50:0.95 step 0.05, 9 classes, maxDets 100, `--conf 0.001`, FP16, batch 16) and re-confirmed under seeds 0/1/2 with `cudnn.deterministic=True` by `eval_ci.py`. On the official DsPCBSD+ validation split (**2,051 images, 4,092 GT boxes**) the released checkpoint reaches **mAP@0.5:0.95 = 0.5397, mAP@0.5 = 0.8677**, with AP_small/medium/large = 0.4563/0.6012/0.7386. Per-class AP exposes the real bottleneck: instance count and AP are *inversely* correlated (SP is 22.7% of the validation boxes yet scores lowest at 0.4025; SH is rarest at 4.1% and scores 0.5805), and the mean AP@0.5 − AP@0.5:0.95 gap of 0.327 means **localization precision, not detection recall, dominates the loss**. The 500-image deployment audit (protocol fixed in `inference/infer/eval_500.py`, numbers author-recorded) shows misses dominating false alarms — 245 FN vs 103 FP, recall 0.757 against precision 0.881 — i.e. the model under-reports rather than over-reports, and misses concentrate in sub-20-pixel CS/CFO/SC. The training-loop EMA value 0.5411 (kept in `inference/infer/class_names.json`) is a *different measurement* from 0.5397; both must not be conflated, and 0.5397 also coincides numerically with the v11a epoch-8 EMA row. Three honesty caveats are enforced in the docs: `--nms-iou` is parsed but never applied (RF-DETR is NMS-free, so every number here is reported without NMS), all numbers come from the same split used for checkpoint selection (mild selection bias, no test set, no cross-dataset evaluation), and multi-seed CI only measures inference determinism, not training variance — so differences smaller than ~0.005 are within observed EMA oscillation. The internal YOLO26x baseline of 0.4896 is explicitly downgraded to an author-recorded figure with no shipped evidence; the published Co-DETR (0.492) and YOLOv6-L6 (0.514) results on the same split are used as external references instead.
