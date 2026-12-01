# 實驗日誌 / Experiment Log

這些檔案是 2026-07-28 ～ 2026-07-30 期間的**逐日研究紀錄摘要**，目的是讓讀者看到「0.5397 這個數字是怎麼被挑選出來的」，而不只是最後一列表格。

| 檔案 | 日期 | 主題 | 對應公開文件 |
|---|---|---|---|
| `01-baseline-ceiling.md` | 2026-07-28 | 內部基準與「何謂有效改進」的判定準則 | `docs/results.md` 5 |
| `02-archived-directions.md` | 2026-07-29 | 13 項初步測試的封存清單 | `docs/results.md` 4.3 |
| `03-third-path-attempt.md` | 2026-07-29 | 第一條 DETR 路徑（512／704 解析度探索）與六條教訓 | `docs/reproduction.md` 8 |
| `04-v6-v8-chain.md` | 2026-07-30 | v4→v8 連續五次 run 的失敗原因與 bf16 續訓 bug | `docs/reproduction.md` 8 |
| `05-ann-json-bug.md` | 2026-07-30 | 「Windows COCOeval 死鎖」的真因：標註檔路徑 | `docs/reproduction.md` 2.2 |
| `06-v9-first-sota.md` | 2026-07-30 | 修復後的首次前進：v9 ep7 EMA 0.5403 | `docs/results.md` 4.1 |
| `07-v11a-final-sota.md` | 2026-07-30 | 降學習率收尾：v11a ep9 EMA 0.5411（釋出權重） | `docs/results.md` 4.1 |
| `08-v12-ceiling-confirmed.md` | 2026-07-30 | 三個單變數探索全無進展 → 判定配方天花板 | `docs/results.md` 4.2 |

## 閱讀須知

1. **這些都是 C 級證據**（作者在訓練當下從 `metrics.csv`／終端輸出抄錄，未經獨立複評）。A 級證據只有一份：`inference/infer/class_names.json` 的 pycocotools 重評彙總。
2. **原始產物不在倉**：`metrics.csv`、`runs/`、checkpoint 依 `.gitignore` 排除，因此這些數字可「同協定重跑」但無法「逐位覆核」。
3. **日誌保留當時的錯誤判斷**（例如第 03 篇把 dataset 路徑 bug 誤記成 Windows 死鎖），因為修正過程本身就是這組紀錄的價值；每篇結尾會註明後續翻案。
