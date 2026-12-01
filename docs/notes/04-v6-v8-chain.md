# 04｜v4→v8：五次連續失敗與 bf16 續訓 bug（2026-07-30 凌晨）

> 本檔原是開發期間的內部工作紀錄（含 agent session 標識、操作指引與本機絕對路徑）。此處為**整併後的公開摘要**：移除內部格式與私人資訊，保留數值、判定與翻案過程；數值等級與限制見 `docs/results.md` 0。


## run 鏈與各自死因

| Run | 開始時間 | 起點 | 結果 | 停止原因 |
|---|---|---|---|---|
| v4 | 00:49 | 自舊 run 的 `last.ckpt` 續訓 @ 640 | 在第 25 epoch 的 step 5/5992 中斷 | **bf16 + fused Adam 的 dtype 不相容** |
| v5 | 00:51 | 從頭訓 @ 640 | 停在 ep0 30% | 手動中止（v4 出錯後先停） |
| v6 | 01:01 | 從頭訓 @ 640 | 停在 ep0 56% | 手動中止；但 sanity-check 的 mAP 0.0003 已觸發 `ModelCheckpoint` 寫出 `checkpoint_best_ema.pth` |
| v7 | 01:20 | 想用 v6 的 `last.ckpt` | **立即失敗** | v6 沒跑完第一個 val，`last.ckpt` 根本不存在（`FileNotFoundError`） |
| v8 | 01:22 | v6 的 `checkpoint_best_ema.pth` | ep1–3 完成，EMA 到 0.5222 | ep4 的 val 卡住（真因見第 05 篇） |

## v8 實測逐 epoch（`metrics.csv` 原始值，四捨五入至小數第 4 位）

| Epoch | mAP@0.5:0.95 | mAP@0.5 | EMA mAP@0.5:0.95 |
|---|---|---|---|
| 1 | 0.4508 | 0.7637 | 0.4664 |
| 2 | 0.4856 | 0.8106 | 0.5103 |
| 3 | 0.4990 | 0.8270 | 0.5222 |

**同一份日誌的當時摘錄與 CSV 有出入**（原紀錄寫 0.4618／0.5042／0.5142，且把 ep1 寫成 0.4508 與 0.4618 兩種）。本倉以上表（CSV 值）為準，並把這處落差留在此處作為「手抄紀錄不可靠」的實例。

## 兩條至今沿用的規則

1. **續訓載入 `checkpoint_best_ema.pth`，不要載 `last.ckpt`**：後者含 optimizer 狀態，混上 bf16 + fused Adam（Blackwell 顯卡）會觸發 `params, grads, exp_avgs, and exp_avg_sqs must have same dtype...`；純權重的 EMA 檔讓 fused Adam 重建乾淨的 bf16 optimizer。
2. **`ModelCheckpoint(monitor=ema_mAP_50_95, mode=max)` 會在訓練開始約 30 秒內就寫出第一個 `best_ema`**（即使是 sanity-check 的 mAP 0.0003）。因此「best_ema 存在」不代表訓練有進展，也代表 **checkpoint 是在 val 上挑選的** → 這就是 `docs/results.md` 6 節選擇偏倚聲明的來源。
