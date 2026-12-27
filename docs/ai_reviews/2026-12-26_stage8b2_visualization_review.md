# Stage 8B-2 Visualization Implementation 紀錄與自我審查

- **日期**：2026-12-26
- **工具**：Antigravity
- **範圍**：`scripts/visualize_results.py`、`tests/test_visualize_results.py`、`outputs/visualizations/patchcore_transistor_{metrics,runtime}.png`

---

## 1. 實作摘要

- 使用純 **Matplotlib**（`Agg` 後端，未使用 `seaborn`）實作 `scripts/visualize_results.py`，讀取既有的 `outputs/results/benchmark_summary.csv` 產出兩張 300 DPI PNG 圖表：
  - Metrics：`Image AUROC`、`Image AP`、`Pixel AUROC`、`Pixel AP`
  - Runtime：`Training Time`、`Inference Time`
- 支援 CLI 參數：`--model`（預設 `PatchCore`）、`--category`（預設 `transistor`）、`--output-dir`（預設 `outputs/visualizations`）、`--csv`（預設 `outputs/results/benchmark_summary.csv`）。
- 多筆相同 Model / Category 的實驗紀錄依 `timestamp` 排序並以 grouped bar chart 分別呈現（`Run 1 (timestamp)`、`Run 2 (timestamp)`…），不平均、不挑筆、不捏造數據。
- 錯誤處理：明確捕捉並提示 CSV 不存在（`FileNotFoundError`）、空檔/缺 header、缺必要欄位、篩選後無資料、數值空白/非數值/無限值（`ValueError`）；CLI 直接執行失敗時輸出 `Error: ...` 至 stderr 並回傳 exit code `1`；若數值驗證失敗則不建立輸出目錄與圖檔。
- 未修改任何既有實驗結果、CSV 格式、模型、Dataset Adapter 或 `EvaluationEngine`。

---

## 2. 真實實驗圖表產出與數值核對

執行指令：`conda run -n mvtec-benchmark python scripts/visualize_results.py`

來源資料：`outputs/results/benchmark_summary.csv`（2 筆真實 PatchCore / transistor 紀錄）：

| Run | Timestamp | Image AUROC | Image AP | Pixel AUROC | Pixel AP | Training Time | Inference Time |
|---|---|---:|---:|---:|---:|---:|---:|
| Run 1 | `2026-12-25 16:46:45` | `1.0000` | `1.0000` | `0.9781` | `0.6732` | `42.28 s` | `5.10 s` |
| Run 2 | `2026-12-25 17:52:30` | `1.0000` | `1.0000` | `0.9788` | `0.6775` | `40.78 s` | `4.09 s` |

產出檔案：
- `outputs/visualizations/patchcore_transistor_metrics.png`
- `outputs/visualizations/patchcore_transistor_runtime.png`

---

## 3. 自我檢查發現與修正

- 首次產圖時 Matplotlib 對 `DejaVu Sans` 印出 3 行 `findfont: Failed to find font weight medium for DejaVu Sans, now using 400.`。
- 已將 3 處 `fontweight="medium"` 改為 `fontweight="normal"`，重新產圖與重跑完整 `pytest` 後，輸出已完全乾淨無 `findfont` 警告。

---

## 4. 驗證結果

- **環境**：Conda `mvtec-benchmark`（Python 3.11.18, pytest 9.2.0, matplotlib 3.11.2）。
- **完整測試**：`$env:PYTHONPATH = ".;src"; conda run -n mvtec-benchmark python -m pytest -v` → **86 passed, 2 warnings**（原本 75 項全數通過無退步；新增 `tests/test_visualize_results.py` 11 項全數通過；2 個警告皆來自第三方 `timm` / `anomalib` 的 `FutureWarning`）。
- **真實產圖與視覺確認**：兩張 PNG 已實際產生，標題含 Model / Category 與 Run 數，座標軸、圖例、數值標註均清晰無重疊。

---

## 5. 限制與後續待辦

- 目前僅有單一模型（`PatchCore`）與單一類別（`transistor`）的真實 CSV 紀錄，跨模型／跨類別對比圖需待其他模型或類別實驗完成後方可產出。
- 尚未支援多模型跨圖比較或異常熱圖（anomaly heatmap）視覺化（依本次範圍刻意未納入）。

## Resolution Status

| Finding | Status | Current result |
|---|---|---|
| Metrics / Runtime charts 基本產出 | Addressed | Charts script 與測試已存在 |
| 多模型、多類別與 run-level 隔離 | Pending | Stage 10/12 仍確認 Charts 未依 run_id 隔離 |
## Resolution Status — Current (2026-12-27)

| Finding | Status | Evidence |
|---|---|---|
| Metrics/runtime chart generation | Done | Visualization tests pass and current README documents the generated outputs. |
| Chart filenames omit run_id | Accepted limitation | visualize_results.py still names charts by model/category, so reruns can overwrite them. |
