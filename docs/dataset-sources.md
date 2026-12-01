# 資料來源與授權 / Dataset Sources & Licensing

> 本專案為**工業檢測研究用途**（PCB 表面瑕疵自動光學檢測），非醫療應用、非商業保證方案。

## TL;DR

- 本倉庫**不含**任何 DsPCBSD+ 原始影像、`_annotations.coco.json`、增強後的複本或模型權重。
- 上游資料集 `DsPCBSD+` 由 Lv (2024) 發布於 Figshare，標示授權為 **CC BY 4.0**（非「僅限研究」，但**必須署名**）。本倉仍選擇不隨附資料，理由見〈為什麼不隨倉發布〉。
- 使用本倉任何 checkpoint 或重現任何數字之前，請先自行向上游取得資料，並同時遵守上游授權與本倉 MIT 授權。

---

## 1. 上游資料集身分 / Provenance

| 項目 | 內容 |
|---|---|
| 名稱 | DsPCBSD+（Dataset of PCB Surface Defect, plus edition） |
| 任務 | 9 類 PCB 表面瑕疵之邊界框偵測 |
| 影像 | 10,259 張 JPG，226 × 226，來自實際產線 AOI 設備（內層／外層板，蝕刻後） |
| 標註 | 20,276 個手動繪製 bbox；YOLO 與 COCO 兩種格式，由 LabelImg VOC XML 轉換 |
| 官方切分 | 8 : 2 隨機 → train 8,208 張／16,184 標註；val 2,051 張／4,092 標註 |
| 類別代碼 | SH, SP, SC, OP, MB, HB, CS, CFO, BMFO |
| 發布者 | Shengping Lv（South China Agricultural University）等，2024-06-08 |
| 正式連結 | <https://figshare.com/articles/dataset/DsPCBSD_/24970329>，DOI `10.6084/m9.figshare.24970329.v1` |
| 說明論文 | Lv et al., *A dataset for deep learning based detection of printed circuit board surface defect*, Scientific Data 11:811, 2024. DOI `10.1038/s41597-024-03656-8` |
| 授權 | **CC BY 4.0**（Figshare API 於 2026-11-30 回報之 `license.name`） |
| 單一檔案 | `DsPCBSD+.zip`，128,541,608 bytes（≈122.6 MiB） |

### 上游原始基準（作為外部對照，非本倉重現目標）

| 模型 | AP@0.5:0.95 | AP@0.5 | 輸入解析度 |
|---|---|---|---|
| Co-DETR（官方訓練） | 0.492 | 0.848 | 1333 × 800 |
| YOLOv6-L6（官方訓練） | 0.514 | 0.851 | 1280 × 1280 |

本倉最佳配置的 pycocotools 重評值為 **mAP@0.5:0.95 = 0.5397 / mAP@0.5 = 0.8677**（來源：`inference/infer/class_names.json`，詳見 `docs/results.md`）。兩者使用**同一個 val split**（影像數與標註數完全一致，見第 4 節），但輸入解析度與訓練配方不同，因此此對照只能解讀為「同資料、不同設定」的方向性比較，**不是**受控基準測試。

---

## 2. 取得步驟 / How to Obtain

### 方式 A — Figshare（建議，授權來源最直接）

```bash
# 1) 建立本倉預期的放置位置（名稱可自行決定，以下皆為相對路徑）
mkdir -p data/raw

# 2) 直接下載單一 zip（约 122.6 MiB）
curl -L -o data/raw/DsPCBSD+.zip \
  "https://ndownloader.figshare.com/files/44069552"

# 3) 解壓縮，預期得到 Data_YOLO/ 與 Data_COCO/ 兩個子目錄
unzip -q data/raw/DsPCBSD+.zip -d data/raw/DsPCBSD+
```

下載後請核對 MD5：`508334b65bdaea7336f4c1b5d5a80a81`（Figshare 提供的 `supplied_md5`）。

### 方式 B — Kaggle 鏡像

Kaggle 上存在名稱相同的轉載資料集頁面。若改用該管道，**該頁面當下標示的授權條款會成為你實際副本的拘束條件**，須自行確認是否與 Figshare 原發布一致；本倉所有數字均以 Figshare 原始版本為基準。

### 本倉預期的目錄結構

```
data/
├── raw/DsPCBSD+/
│   └── Data_YOLO/
│       ├── images/{train,val}/*.jpg
│       └── labels/{train,val}/*.txt
└── coco_rfdetr/DsPCBSD+_coco_rfdetr/      # 由腳本產生，勿手改
    ├── train/{_annotations.coco.json, images/}
    └── valid/{_annotations.coco.json, images/}
```

上述前兩層由上游 zip 解壓而來，後者由本倉腳本產生。`data/` 已列入 `.gitignore`，`git status` 永遠不應該看到它。

---

## 3. 為什麼不隨倉發布 / Why the Data Is Not Shipped

1. **展示規格明令「資料與權重不進 Git」**：本倉以純程式碼 + 文件的形式發布（GitHub Free 的 LFS 僅 10 GiB 儲存／10 GiB 月流量、單檔 100 MB 上限），因此不使用 LFS、不存放 `.pt/.pth/.ckpt/.json` 標註檔。
2. **體積與重複散布**：原始 zip 約 122.6 MiB；本倉實際使用的衍生目錄（增強後 train COCO，含實際拷貝影像與 `_annotations.coco.json`）經常用 `git` 追蹤會膨脹至 GB 等級，且那是上游資料的**副本**而非本倉貢獻。
3. **來源與授權可追蹤性**：一旦把衍生標註檔收進本倉，下游使用者容易誤認為本倉自有授權，並遺漏對 Lv (2024) 的 CC BY 4.0 署名義務。改由使用者自行向上游取得，授權鏈最乾淨。
4. **可重現性不受影響**：本倉把「資料準備」全部寫成可執行腳本（第 4 節），只要有上游 zip 就能還原出與論文相同的輸入；驗證集規模與標註數已逐項核對（第 5 節）。

> 注意：`DsPCBSD+` 的名稱容易與「研究用途」混淆。上游 Figshare 條目為 CC BY 4.0，**允許再散布與改作，但要求署名**。本倉選擇不隨附，是出於上述工程與授權鏈理由，而不是因為上游禁止再散布。若你打算把本倉成果用於產品線，仍須自行評估 CC BY 4.0 之外的事項（例如產線影像的商業授權、patent、以及本倉 README〈限制與免責〉所列的精度界線）。

---

## 4. 倉內負責資料準備的腳本 / In-Repo Data Preparation Scripts

| 腳本（相對路徑） | 職責 | 關鍵參數與預設值 |
|---|---|---|
| `src/data/augment.py` | copy-paste 類別再平衡 + per-paste 光度前處理；**永不修改原始資料**，只在旁側寫出 `DsPCBSD+_aug/` | `--data DsPCBSD+/data.yaml`、`--out DsPCBSD+_aug`、`--target 1.0`、`--feather 3`、`--min-vis 0.5`、`--max-obj 3`、`--max-extra 5000`、`--exclude-bg SP,SC`、`--seed 42`、`--no-photo`、`--dry-run`、`--self-test` |
| `src/data/yolo2coco.py` | YOLO txt + `train.txt` → COCO 目錄（symlink，失敗改 copy）；docstring 記錄本倉實際規模 **train 11,972 張 / val 2,051 張** | `--dry-run`、`--copy-only`；`NAMES` 固定為 9 類順序 |
| `src/training/train_rfdetr.py` | 內含 `yolo_to_coco_dataset()`：把 YOLO 資料直接寫成 RF-DETR 要求的 Roboflow-COCO 版面（`{train,valid}/_annotations.coco.json` + `images/`），並在缺檔時自動建檔 | `--data`、`--out-dataset-dir DsPCBSD+_coco_rfdetr`、`--model`、`--resolution`、`--batch`、`--grad-accum`、`--lr`、`--epochs`、`--resume`、`--name` |
| `src/fix_ann_filenames.py` | 一次性修復：把標註檔 `file_name` 補上 `images/` 前綴（根因說明見 `docs/reproduction.md` 的「那個被誤診半年的 bug」） | 讀 `PCBDIR` 環境變數，預設目前目錄；針對 `{train,valid}/_annotations.coco.json` |
| `src/data/make_kfold.py` | 產生 k 折 yaml 與 `folds_manifest.json`，供 5-fold ensemble 實驗；原 `data.yaml`/`train.txt` 不動 | `--k 5`、`--seed 42`、`--src-yaml DsPCBSD+_aug/data.yaml` |
| `src/evaluation/eval_embedding_leakage.py` | 以 ImageNet 預訓練 ResNet50 embedding 計算「每張 val 圖 vs 最近 train 圖」的餘弦相似度，量化增強造成的訓練／驗證洩漏 | `--device cpu`、`--max-train 0`、`--max-val 0`、`--topk 3`、`--out runs/detect/embedding_leakage`；判定門檻為 **0.95 警告**／**0.98 高風險** |
| `src/parse_metrics.py` | 從 stdin 讀訓練 `metrics.csv`，輸出逐 epoch 的 `mAP50_95 / EMA / mAP50` 精簡表 | 讀取欄位 `val/mAP_50_95`、`val/ema_mAP_50_95`、`val/mAP_50`、`epoch` |

前處理重點（全部來自 `src/data/augment.py` 的程式碼，非口述）：

- **rarest-first running counter**：以原始實例數排序稀有類，逐類補到 `max(原始實例數) / target`，並把「背景圖原本保留的框」一併計入 running counter，避免過度補貼。
- **per-paste 光度擾動**：只對被貼上的 ROI patch 套用 CLAHE（clip 2.0，tile 8×8）、gamma（0.7–1.3）、高斯雜訊（σ 5–15，機率 0.5），整張背景不動 → 增加稀有類多樣性而不擴大多數類。
- **貼上約束**：`feather` 邊界羽化、`min_vis=0.5` 可見度下限、每張合成最多 3 個新目標；`SP`、`SC` 類別的影像永不作為貼上背景。
- **驗證集誠實原則**：`write_merged_yaml()` 把 `train` 指向「原始 + 合成」清單，但 `val` 固定指回**原始未增強**的驗證集，保證評估分佈與上游一致。

---

## 5. 本倉實際使用的切分 / Verified Split

| 事實 | 數值 | 本倉檔案證據 |
|---|---|---|
| 評估切分 | DsPCBSD+ **val** split | `inference/infer/class_names.json` → `sota_metrics.evaluated_on` |
| 驗證影像數 | 2,051 | 同上；並與上游論文的 2,051 一致 |
| 驗證標註數 | 4,092 GT bboxes | 同上；並與上游論文的 4,092 一致 |
| 訓練影像數（增強後轉 COCO） | 11,972 | `src/data/yolo2coco.py` docstring |
| 上游原始訓練影像數 | 8,208（10,259 − 2,051） | 上游論文；本倉的 11,972 = 8,208 原始 + 3,764 張合成 |

影像數與標註數與上游論文的官方 val split **完全相同**，這是「驗證集未遭本專案增補或篩選」的直接證據；本倉所有 mAP 均在此切分上計算。

---

## 6. 類別定義對照（重要差異，請先讀）

上游論文按「成因／位置／形態」定義 9 類；本倉兩個 `class_names.json` 所寫的英文說明**與上游定義不完全一致**。類別**代碼與順序**（checkpoint 輸出索引所依據者）為 `SH, SP, SC, OP, MB, HB, CS, CFO, BMFO`，此順序在 `inference/infer/class_names.json`、`inference/infer/class_names.json`、`src/data/yolo2coco.py` 三處一致；但說明文字請以下表左欄為準。

| 代碼 | 上游 DsPCBSD+ 定義（建議採用） | 本倉 `class_names.json` 現有說明 |
|---|---|---|
| SH | Short（銅箔殘留造成的短路） | solder hole |
| SP | Spur（導體邊緣的尖刺狀突起） | spurious copper |
| SC | Spurious copper（基材／孔內／銅面上的多餘銅） | short circuit |
| OP | Open（導體斷路） | open circuit |
| MB | Mouse bite（導體邊緣凹陷／缺刻） | mouse bite |
| HB | Hole breakout（孔中心偏離環形焊盤） | hole breakout |
| CS | Conductor scratch（導體／銅面刮傷） | copper splash |
| CFO | Conductor foreign object（導體上的異物／污染） | conducting filament |
| BMFO | Base material foreign object（基材上的異物／污染） | burnt mark / fake open |

**判斷**：本倉不改動 `class_names.json` 的 `classes` 順序（改動會讓可視化與既有輸出錯位，且無法在不重新執行評估的情況下驗證），但在此標示說明文字的落差，並在 README〈重點成果〉中刻意**只使用類別代碼**呈現 per-class AP，避免以不正確的英文 gloss 誤導讀者。待上游原文與內部標註規範比對完成後，再一次修正兩份 JSON 的 `class_descriptions`。

---

## 7. 署名建議 / Attribution

使用本倉 + DsPCBSD+ 的研究產出時，建議同時給出：

```bibtex
@article{Lv2024DsPCBSD,
  author  = {Lv, Shengping and Ouyang, Bin and Deng, Zhihua and Liang, Tairan
             and Jiang, Shixin and Zhang, Kaibin and Chen, Jianyu and Li, Zhuohui},
  title   = {A dataset for deep learning based detection of printed circuit board surface defect},
  journal = {Scientific Data},
  volume  = {11},
  pages   = {811},
  year    = {2024},
  doi     = {10.1038/s41597-024-03656-8}
}
```

以及本倉的引用格式（見 `README.md` 第 10 節）。程式碼為 MIT（`LICENSE`），資料為 CC BY 4.0（上游），兩者不得混為一談。

## 8. Open questions / 仍需人工確認

1. 若你改由 Kaggle 鏡像取得資料，請補填該頁面的授權標示，並確認 zip 內容與 Figshare `MD5 508334b65bdaea7336f4c1b5d5a80a81` 一致。
2. 第 6 節的說明文字落差需由作者確認當初 LabelImg 專案的類別命名依據，再決定是否修正 `inference/infer/class_names.json` 與 `inference/infer/class_names.json` 的 `class_descriptions`。
