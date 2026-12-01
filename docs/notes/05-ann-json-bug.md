# 05｜被誤診為「Windows 死鎖」的路徑 bug（2026-07-30）

> 本檔原是開發期間的內部工作紀錄（含 agent session 標識、操作指引與本機絕對路徑）。此處為**整併後的公開摘要**：移除內部格式與私人資訊，保留數值、判定與翻案過程；數值等級與限制見 `docs/results.md` 0。


**一句話**：反覆出現的「COCOeval 在 Windows 卡死」其實是**資料路徑 bug**，一行修復就解決，與 Windows、Lightning、COCOeval、multiprocessing 都無關。

## 成因鏈（每一環都有檔案位置）

1. `src/training/train_rfdetr.py` 的 `yolo_to_coco_dataset()` 把 `images[].file_name` 寫成**裸檔名**（`"file_name": img_path.name`，第 83 行）。
2. rfdetr 的 `build_roboflow_from_coco()` 把 `img_folder` 設為 `{split}/`，而不是 `{split}/images/`。
3. torchvision 的 `CocoDetection` 直接 `os.path.join(self.root, file_name)` → 找 `{split}/0014089.jpg`。
4. 實際影像在 `{split}/images/0014089.jpg` → 驗證載入器擲 `FileNotFoundError`，症狀卻是「程序還活著、GPU 0%、沒有新 log」。

## 驗證方式（當時）

- 修復前：啟動即 `FileNotFoundError`。
- 修復後：sanity-check 立刻得到 **mAP@0.5:0.95 = 0.5118**（mAP@0.5 = 0.9168、Recall = 0.943）；再訓 1 epoch 後 v9 ep4 的 EMA 為 **0.5291**，已勝過 v8 ep3 的 0.5222。
- 另以 `torchvision.datasets.CocoDetection(...)[0]` 確認回傳 226×226 影像與 1 個目標框。

## 本倉採用的修法與它的代價

- **Option A（已提供）**：`src/fix_ann_filenames.py` 對 `train`、`valid` 兩個 split 補 `images/` 前綴，冪等（已補過的會跳過）。這是 `docs/reproduction.md` 2.2 列為**必做步驟**的原因。
- **Option B（刻意未做）**：把產生端改成 `"file_name": f"images/{img_path.name}"` 屬根治，但 `train_rfdetr.py` 與 `yolo2coco.py` 目前維持原樣，以保留「當時產出的檔案內容」與已釋出指標的對應關係。**若你重建資料集，請務必接著跑 Option A 的腳本。**

## 仍未解的一處矛盾（誠實保留）

v6／v8 同樣帶著這個有缺陷的 ann json，卻都產出了正常的 val mAP（v8 ep1–3 見第 04 篇）。可能的解釋是該檔案在 v8 與 v9 之間被其他程序重寫過（檔時間戳與 PowerShell 顯示的「建立時間」曾被誤讀）。由於現有修復在任何情況下都有效，作者當時選擇不再追查；本倉保留這個未解項，而不是把它寫成已證實的結論。

## 可帶走的檢查清單

1. 症狀像 runtime bug 時，**先查資料路徑**。
2. 「程序還活著」不等於「還在做事」——先比對 `metrics.csv` 有沒有新增列。
3. 用 rfdetr 的 Roboflow-COCO 版面時：目錄要是 `{split}/{_annotations.coco.json, images/*.jpg}`，而 `file_name` 必須是**相對於 `{split}/` 的 `images/xxx.jpg`**。
4. 檔案時間要區分 Birth／Modify／Access，別只看一個欄位。
