---
title: PCB Defect Detection — 互動推論 Demo
emoji: 🔍
colorFrom: indigo
colorTo: gray
sdk: gradio
sdk_version: 6.32.0
app_file: app.py
pinned: false
license: other
license_name: mit-code-cc-by-data
license_link: https://github.com/NextBai/pcb-defect-detection/blob/main/LICENSE
short_description: Live 9-class PCB defect inference on RF-DETR-L (bilingual, free CPU)
tags:
  - pcb
  - defect-detection
  - object-detection
  - rfdetr
  - research
  - gradio
---

# PCB 表面缺陷偵測：互動推論 Demo ／ Interactive Inference Demo

> **本目錄是 Python／Gradio 版，在地執行。** Hugging Face 免費帳號建立 Python 容器 Space 會直接得到
> `402 Payment Required`（本專案實測），所以**線上互動改由純前端 Static Space 承擔**：
> <https://huggingface.co/spaces/LawrenceBai/pcb-defect-demo>（推論跑在訪客瀏覽器，影像不上傳）。
> 這一版的價值是：要用 GPU、要跑批次、或想改程式時，它是可直接執行與測試的原始碼——
> `pip install -r requirements.txt && python app.py` 就能起在 `http://127.0.0.1:7860`。
> 檔頭 frontmatter 維持 Space-ready，日後若有 PRO 額度可直接部署同一份 `app.py`。
>
> **This directory is the local Python／Gradio version.** Free HF accounts get `402 Payment Required`
> when creating a Python-container Space (measured in this project), so the hosted interactive demo is
> the pure front-end Static Space linked above. Keep this one when you want GPU, batch runs, or code
> you can execute and test; the frontmatter stays Space-ready for a future PRO tier.

**這是可操作的推論介面**：點內建範例圖或上傳自己的 PCB 影像，即時得到 9 類缺陷的邊界框與信心度。
靜態的成果彙整與決策脈絡請看另一塊板子 <https://huggingface.co/spaces/LawrenceBai/pcb-defect-results>；
兩者用途不同，並存而非互相取代。

This is the **live inference interface**: click a built-in example or upload your own PCB image
and get 9-class defect boxes with confidence scores. The static results & decision board lives at
<https://huggingface.co/spaces/LawrenceBai/pcb-defect-results>. The two serve different purposes and
coexist; neither replaces the other.

| 項目 Item | 內容 |
|---|---|
| 模型 Model | RF-DETR-Large，9 類，三階段接力微調（v8 → v9 → v11a，10 個記錄 epoch） |
| 權重 Weights | <https://huggingface.co/LawrenceBai/rfdetr-l-pcb-defect>（載入前核對 SHA-256） |
| 程式碼 Code | <https://github.com/NextBai/pcb-defect-detection> |
| 線上互動（瀏覽器端） | <https://huggingface.co/spaces/LawrenceBai/pcb-defect-demo> — 同一份權重，純前端 ONNX |
| 靜態結果板 Board | <https://huggingface.co/spaces/LawrenceBai/pcb-defect-results> |
| 硬體 Hardware | 本機 CPU（2 執行緒實測）；HF 免費 CPU basic 為 2 vCPU／16 GB，但免費帳號無法託管 Python 容器 |
| 授權 Licence | 程式碼 MIT／影像 CC BY 4.0（見下方「資料來源與授權」） |

## 操作方式 ／ How to use

1. 點下方任一張「內建範例」即立即推論（約 1–2 秒），或自行上傳 JPG／PNG。
2. **拖動**「信心度門檻」滑桿後放開，會以同一張圖重跑；門檻越低框越多、偽陽也越多。
3. 若直接**輸入**數值，介面不會自己跑（避免拖曳過程被連續事件淹沒），請按「推論」按鈕；
   滑桿標籤上寫了這個約定。
4. 切換「顯示類別與信心度標籤」勾選框會自動重跑同一張圖，取消後只看純框。
5. 結果下方的摘要會列出框數、類別分佈、門檻、耗時與輸入規格；若是內建範例，還會附上與官方標註
   的實測對帳（命中／漏失／多餘）。自行上傳的影像不比較標註，因為沒有官方 GT 可比。

Click any built-in example to run inference immediately (about 1–2 s), or upload your own JPG／PNG.
**Dragging** the confidence slider reruns on release; **typing** a number does not auto-run (so a slow
drag cannot flood the single-worker queue) — press the Run button instead, as the slider label says.
Toggling the label checkbox reruns automatically. Summaries list box count, class distribution,
threshold, elapsed time and input format, and for built-in examples also the measured agreement
against official annotations; uploaded images are not compared because they have no ground truth.

## 效能實測 ／ Measured performance

本機以同版本（`torch 2.11.0+cpu`、`rfdetr 1.8.3`、2 執行執行緒，對齊免費實例的 2 vCPU）量測：

| 指標 Metric | 實測值 |
|---|---|
| 冷啟動到第一個結果 | 約 25.3 秒（import 6.0 s + 載入 0.8 s + 首次推論 18.5 s） |
| 暖機後單張延遲 | 中位 1,202 ms（12 張分佈 1,095–1,290 ms） |
| 記憶體峰值 RSS | 約 687 MiB |
| 2048×2048 上傳 | 1,179 ms（模型內部固定縮到推理解析度 704×704，大圖不增加推論時間，只增加解碼） |

The first call pays RF-DETR's lazy graph build (~18 s); warm calls settle near 1.2 s. Inputs are
resized to the released checkpoint's inference resolution (704 × 704; training ran at 640 × 640)
internally, so oversized uploads cost decode time, not inference time.

推論採**單併發排隊**（`default_concurrency_limit=1`）：同時只跑一張，其餘排隊，避免 2 vCPU 被擠爆
而全員超時。上傳防呆上限為 15 MB、4,000 萬像素、邊長 ≥ 32 px。

Inference is single-flight so two vCPUs are never oversubscribed. Upload caps: 15 MB, 40 MP, min
side 32 px.

## 瀏覽器實測 ／ Browser verification

以真實瀏覽器（非 API 直打）對本機同一份 `app.py` 走過一遍，桌面 1536 px 與手機 390 px 都測：

| 情境 | 實測結果 |
|---|---|
| 點內建範例圖 | 點擊到結果出現 1.37 s（伺服器端推論 1.03 s），輸出 5 框／4 類，與 `provenance.json` 記的 5/5 命中一致 |
| 上傳自己的影像 | 走 upload 事件即跑；因為沒有官方標註，摘要自備註區不再出現對帳行（預期行為） |
| 拖曳滑桿到 0.50 | 放開即重跑，門檻顯示同步更新 |
| 輸入 0.70 後按「推論」 | 正常重跑（2 框）；單純輸入不會自己跑，已寫進滑桿標籤 |
| 切換標籤勾選框 | 自動重跑；同一張圖的輸出 PNG 從 8,834 → 7,310 bytes（標籤真的消失了） |
| 上傳 49.2 MB JPG | 擋下並顯示雙語原因「檔案超過 15 MB 上限」 |
| 上傳 7,500×7,500 PNG（僅 0.2 MB） | 擋下「解析度過高（7500×7500，上限 40 百萬像素）」——證明上限查的是像素數而非檔案大小 |
| 上傳 16×16 JPG | 擋下「邊長小於 32 px 無法可靠推論」 |
| 空輸入按推論 | 不拋錯，顯示「請先點擊內建範例或上傳一張 PCB 影像」 |

390 px 首輪實測抓到**兩個真的破版**：偵測清單的儲存格被雙語重複的定義欄撐到 739 px，而對帳表格在
301 px 容器裡寬 428 px 且父層不會捲動——頁面本身不溢出，代表內容是被剪掉而不是可以左右滑。修法是把
定義欄的英文名詞去重複、給 `Dataframe` 指定欄寬，並用 `style.css` 讓表格容器自己橫向捲動。修正後同
一組量測：對帳表格容器 `overflow-x: auto` 且 795 px 內容可滑、虛擬表格 600 px 可滑、整頁溢出 0 px。

A real browser (not just API calls) was driven through this same `app.py` at 1536 px and 390 px. The
first mobile pass found genuine clipping — the ledger table was 428 px wide inside a 301 px container
that could not scroll — fixed by de-duplicating the glossary column, setting explicit column widths,
and letting table containers scroll horizontally in `style.css`.

## 檔案組成 ／ Files

`app.py`（介面與推論）、`requirements.txt`（版本鎖定）、`style.css`（窄視窗排版修正）、
`examples/`（五張 JPG 加上 `provenance.json` 來源對帳紀錄）。權重不在這裡，見下方「重現」。

## 資料來源與授權 ／ Data provenance & licence

五張內建範例圖取自公開資料集 **DsPCBSD+**，為 **CC BY 4.0** 授權之再散布：

> DsPCBSD+ by Shengping Lv et al., licensed under **CC BY 4.0**
> (<https://figshare.com/articles/dataset/DsPCBSD_/24970329>, DOI `10.6084/m9.figshare.24970329.v1`).
> Paper: Lv et al., *A dataset for deep learning based detection of printed circuit board surface
> defect*, Scientific Data 11:811 (2024), DOI `10.1038/s41597-024-03656-8`.

程式碼為 MIT（見倉庫 `LICENSE`），資料為 CC BY 4.0（上游）；兩者不得混為一談。
Code is MIT; the imagery is CC BY 4.0. These do not merge.

### 關於「test split」的重要說明 ／ Important note on the split

任務規格原先要求範例圖取自 DsPCBSD+ 的 **test split**，但**上游並未發布 test split**——官方只有
train／val（8:2），本專案的檔案（`docs/reproduction.md`、`docs/results.md`、雙語 README）也早已
明文記錄這個限制。因此「可驗證未參與訓練」的切分只有 val 一個，本目錄收錄的範例圖全部取自 val，
並以腳本逐張比對 `train.txt`、`train.txt.bak` 與 `train_fold0..4.txt`，確認**零命中**後才收錄；
每張圖的來源相對路徑、SHA-256、官方標註框與實測命中狀態寫在 `examples/provenance.json`，可離線重核。

The brief asked for examples from DsPCBSD+'s **test split**, but **upstream publishes no test
split** — only train／val (8:2), a limitation already documented in this project's files. So the
only pool provably absent from training is the validation split, and every example here comes from
it, each cross-checked against all shipped training manifests with zero hits. Paths, SHA-256, official
box counts and measured agreement live in `examples/provenance.json`.

請注意其代價：專案的 mAP（0.5397 mAP@0.5:0.95）也在同一份 val 上計算，checkpoint 亦以 val 挑選，
因此這些範例圖帶有輕微**選點偏倚**，不代表未知產線影像的期望表現。介面刻意收錄了會漏失與會誤報的
範例，而不是只挑全對的圖。

The cost of that ruling: the published mAP (0.5397) is computed on the same val split and checkpoints
were selected on it, so these examples carry mild selection bias and are not an estimate for unseen
production boards. The UI deliberately includes examples that miss and that over-report, not only
perfect ones.

## 邊界與免責 ／ Scope & disclaimer

- **僅研究用途**：本頁面為學術展示，非產線 AOI 設備，**不得作為出貨允收或重工判定依據**。
- 模型只輸出邊界框與信心度，不做缺陷計數、不判好壞、不給重工建議。
- 9 類缺陷名稱沿用 DsPCBSD+ 的縮寫（SH／SP／SC／OP／MB／HB／CS／CFO／BMFO），其定義與上游論文的
  定義在部分類別上並不完全一致，定義對照表見倉庫 `docs/dataset-sources.md`。
- 免費實例閒置後會休眠，下一位訪客會再經歷一次冷啟動；這是免費 plan 的正常行為，不是故障。

**Research use only** — an academic showcase, not a production AOI station; do not use it for
shipment acceptance or rework decisions. Boxes and scores only, no counting, no pass／fail verdict.
Class glossary differences vs. the upstream paper are tabulated in `docs/dataset-sources.md`. Free
hardware sleeps when idle, so the next visitor pays a cold start; that is expected on the free plan.

## 重現 ／ Reproducing

```bash
pip install -r requirements.txt
python app.py            # 本地起介面，預設 http://127.0.0.1:7860
```

權重不在本目錄內，由 `app.py` 透過 `hf_hub_download` 從公開 model repo 取得，並在載入前核對
`checkpoint_best_ema.pth` 的 SHA-256（`481c2ec0…94385b5`）；不符即拒絕啟動。

Weights are not bundled here: `app.py` downloads them from the public model repo and verifies the
checkpoint SHA-256 before loading, refusing to start on a mismatch.
