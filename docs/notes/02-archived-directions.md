# 02｜13 項初步測試的封存清單（2026-07-29）

> 本檔原是開發期間的內部工作紀錄（含 agent session 標識、操作指引與本機絕對路徑）。此處為**整併後的公開摘要**：移除內部格式與私人資訊，保留數值、判定與翻案過程；數值等級與限制見 `docs/results.md` 0。


> **重要限定**：以下每一項都是**未跑至收斂的初步測試**，原始紀錄明寫「premature, not definitively failed」。**不得引用為「已證明無效」的定論**；實作全部留在倉內，可重測。

| # | 方向 | 倉內實作 | 初步結果（C 級作者紀錄） | 為何不能算定論 |
|---|---|---|---|---|
| 1 | NWD 框損失 | `src/losses/nwd_loss.py` | 以精度換極小召回，未提升 mAP | 屬更早的 ablation 脈絡，未在 RF-DETR 配方下重測 |
| 2 | WIoU v3 | `src/losses/iou_losses.py` | 22 epoch 部分訓練 mAP 0.42825 | 未跑至收斂（基準為 100 epoch） |
| 3 | MPDIoU | `src/losses/iou_losses.py` | 框較緊但 mAP 無增益 | 同 1 的脈絡 |
| 4 | SupCon 輔助頭 | `src/losses/supcon_head.py`、`nwd_loss.py` | λ grid（0.05／0.1／0.2／0.5）未跨越 0.49 | grid 窄、單次訓練 |
| 5 | 768 解析度 + P2 頭 | `src/training/train.py --imgsz` | mAP 崩至 0.22 | 崩潰可能來自 LR／warmup 不匹配，非解析度本身 |
| 6 | 知識蒸餾 | `src/training/train.py --distill-model` | Neck 層數錯位 `IndexError` | **屬 API 不相容，不是架構否定** |
| 7 | Varifocal Loss | `src/losses/vfl_loss.py` | 10 epoch mAP 0.143（收斂慢） | 僅 10 epoch；100 epoch 版因 RAM OOM 未執行 |
| 8 | SAHI 切片推論 | `src/evaluation/eval_sahi.py` | slice=112、overlap=0.2 → 較基準 −23% | 226×226 對 112 切片確過小，但未試 slice 160–200 |
| 9 | D-FINE-S（9 類 re-init） | `src/training/train_dfine.py` | ep2 mAP 0.0009 即終止 | lr 2e-5 對 re-init 過高，未做 warmup 補償 |
| 10 | 5-fold WBF ensemble | `src/data/make_kfold.py`、`src/evaluation/eval_wbf_pycocotools.py` | 僅 2 模型融合 mAP 0.4778（−1.2%） | 模型多樣性不足；完整 5-fold 設計完成但**未執行** |
| 11 | DINOv3 + LightlyTrain LTDETR | `src/training/train_dinov3_pcb.py`（fp16 NaN 版）、`train_dinov3_pcb_v2.py`（bf16-mixed 修正版） | 0.17.0 預設精度下 step 100 出現 NaN | **屬數值精度 bug**；修正版已入倉但作者未跑完 |
| 12 | RF-DETR-Small（僅 ep0） | `src/training/train_rfdetr.py --model Small` | ep0 mAP 0.460 | ep0 不等於收斂；後續未重跑 |
| 13 | RF-DETR-Large @ 512（ep1 中斷） | `src/training/train_rfdetr.py --resolution 512` | ep1 mAP 0.447（進度 <5%） | 中途改配置，見第 03 篇 |

## 與公開文件的對應

`docs/results.md` 4.3 呈現其中 11 項（兩項 RF-DETR 早期探測已折進成功主線，不重複計入）。README 的「失敗目錄」敘述以此表為準，並保留「多數結論下得太早」這個限定。
