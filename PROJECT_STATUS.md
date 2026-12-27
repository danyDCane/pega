# MVTec-AD Benchmark Pipeline — 專案狀態

> 最後更新：2026-12-27
>
> 本文件記錄目前專案狀態、已完成工作、待處理事項與 review 結果。完整的使用方式與系統架構請參考 [`README.md`](README.md)。

## 1. 目前摘要

專案已完成 MVTec-AD 異常檢測基準測試流程的主要功能，包含：

- MVTec-AD 與 Dummy 資料集轉接器
- Dummy、PatchCore、PaDiM 模型轉接器
- 評估引擎，以及影像層級 / 像素層級指標
- 單次基準測試 CLI 與批次執行器
- JSON / CSV 結果匯出
- 指標圖、執行時間圖與異常熱圖視覺化
- 15 個 MVTec-AD 類別的 PatchCore / PaDiM benchmark 結果

目前最主要的未完成事項，是尚未完成「從空資料夾開始下載資料集並執行驗證」的完整流程驗證。其餘 review 發現大多已修正，或已明確記錄為可接受的限制。

## 2. 目前實作基準

### 2.1 已完成的元件

| 元件 | 狀態 | 主要位置 |
|---|---|---|
| 資料集轉接器 | 已完成 | `src/benchmark/datasets/` |
| 模型介面 | 已完成 | `src/benchmark/models/base.py` |
| Dummy 模型 | 已完成 | `src/benchmark/models/` |
| PatchCore | 已完成 | `src/benchmark/models/patchcore.py` |
| PaDiM | 已完成 | `src/benchmark/models/padim.py` |
| 評估引擎 | 已完成 | `src/benchmark/engine.py` |
| 評估指標 | 已完成 | `src/benchmark/metrics/` |
| 單次基準測試 CLI | 已完成 | `scripts/run_benchmark.py` |
| 批次基準測試執行器 | 已完成 | `scripts/run_batch_benchmark.py` |
| 結果匯出 | 已完成 | `src/benchmark/utils/exporter.py` |
| 視覺化 | 已完成 | `src/benchmark/utils/`、`scripts/` |
| 單元測試 | 已完成 | `tests/` |

### 2.2 目前可追溯的驗證結果

- `README.md` 記錄的完整測試結果為 **116 passed、2 個 dependency FutureWarning**。
- `docs/results/all_runs.csv` 與 `docs/results/model_category_matrix.csv` 目前包含 30 筆結果，對應 PatchCore 與 PaDiM 各 15 個類別。
- benchmark 結果使用 ResNet-18、224×224 輸入，執行環境記錄為 RTX 3060 Laptop GPU。
- 完整結果摘要位於 [`docs/results/model_summary.csv`](docs/results/model_summary.csv)；類別明細位於 [`docs/results/model_category_matrix.csv`](docs/results/model_category_matrix.csv)。
- 測試指令：

  ```bash
  python -m pytest -o pythonpath=src
  ```

## 3. 待處理事項與已知限制

| 優先級 | 項目 | 狀態 | 說明 |
|---|---|---|---|
| P1 | 從空目錄下載資料集並完成驗證 | 待處理 | 尚未執行從空資料夾開始的完整下載與 benchmark 流程。 |
| P2 | PatchCore 固定 random seed | 已知限制 | 目前 PatchCore 尚未固定 random seed。 |
| P2 | 大型資料的記憶體使用量 | 已知限制 | 部分 prediction / embedding 仍可能累積在記憶體中，尚未完成 peak memory 量測與全面改善。 |
| P2 | 視覺化結果的 run isolation | 已知限制 | chart 檔名目前未包含 `run_id`，多次執行時需留意輸出檔案識別。 |
| P2 | 從已保存結果獨立重新產生 heatmap | 已知限制 | 目前仍需在 benchmark 執行時使用 `--visualize`。 |

## 4. Review 狀態

以下是目前唯一的審查狀態總表。`已接受限制` 表示核心問題已處理，但仍保留已知限制；不代表所有延伸改善都已完成。

| Review | 日期 | 目前狀態 | 目前證據或剩餘限制 |
|---|---|---|---|
| Engine memory review | 2026-12-24 | 已接受限制 | batch iterator 已由測試覆蓋；完整 prediction / embedding 記憶體最佳化仍是限制。 |
| Stage 5D Code Review | 2026-12-25 | 已接受限制 | dtype、global metrics 與 fallback 已驗證；memory 與 fallback 邊界限制仍保留。 |
| PatchCore AUROC Sanity Check | 2026-12-26 | 已接受限制 | data leakage 疑慮已關閉；PatchCore seed 尚未固定。 |
| Stage 8B-1 CLI Review | 2026-12-26 | 已完成 | CLI 與 30 筆 CUDA benchmark 結果已有證據。 |
| Stage 8B-2 Visualization Review | 2026-12-26 | 已接受限制 | charts 已通過測試；檔名仍未包含 `run_id`。 |
| Stage 8B-3 Anomaly Visualization Review | 2026-12-26 | 已接受限制 | heatmap renderer 已測試；獨立重新產生與完整測試集記憶體仍有限制。 |
| Dataset Generalization Audit | 2026-12-27 | 已接受限制 | 15 個類別均已執行；尚未量測 peak memory。 |
| Stage 10 Unified Benchmark Pipeline Integration | 2026-12-27 | 已接受限制 | same-run prediction、heatmap 與 JSON `run_id` 已整合；chart run isolation 與 visualization memory 仍有限制。 |
| Stage 11 PaDiM Model Integration | 2026-12-27 | 已接受限制 | 15 筆 PaDiM CUDA 結果與 CLI integration 已完成；memory 與數值測試限制仍存在。 |
| Stage 12 Full Dataset Benchmark Readiness | 2026-12-27 | 待處理 | 30 筆結果已存在，但從空目錄下載資料集的驗證仍未完成。 |
| README Independent Technical Review | 2026-12-27 | 已完成 | README 已更新，並記錄目前 CLI、輸出路徑與測試結果。 |

審查報告集中於 [`docs/ai_reviews/`](docs/ai_reviews/)。

## 5. 最近完成的工作

### Stage 10：Unified Benchmark Pipeline Integration

- 整合單次基準測試、結果匯出與異常熱圖流程。
- JSON / CSV 結果加入 `run_id` 與執行時間資訊。
- 將同一次執行產生的 prediction 傳入視覺化流程。
- 完成測試與整合審查；目前保留圖表執行識別與視覺化記憶體限制。

### Stage 9A：README Delivery Refinement

- 補齊 README 的專案概述、系統架構、環境設定、資料集格式、CLI、輸出結構、結果與測試說明。
- 對齊目前 PatchCore、PaDiM、批次執行器與視覺化功能的實際行為。

### Stage 8B：CLI 與 Visualization

- 完成單次基準測試 CLI 與依審查結果進行的 CLI 改善。
- 完成指標圖與執行時間圖。
- 完成異常熱圖繪製器與對應測試。
- 補上 Dummy CPU、`cuda:N`、資料集摘要、JSON / CSV 與真實遮罩的驗證。

### Stage 7：結果匯出與摘要

- 完成統一的 JSON / CSV exporter。
- 完成基準測試結果摘要腳本與模型 / 類別摘要。

### Stage 6：PatchCore

- 完成 PatchCore adapter、Anomalib / PyTorch 整合與 coreset sampling。
- 完成 PatchCore 單元測試與 transistor smoke test。

## 6. 歷史紀錄說明

較早的 stage 與 review 曾有不同的中間狀態，例如 `FAIL`、`PASS WITH ISSUES` 或 `Pending`。這些狀態是當時的檢查結果，不能直接視為目前狀態；目前判定以第 3、4 節為準。

若需要追溯每次審查的原始發現、修正內容與驗證方式，請直接查看 [`docs/ai_reviews/`](docs/ai_reviews/)，不要在本文件重複完整審查內容。

## 7. 相關文件

- 使用方式與系統架構：[`README.md`](README.md)
- AI 使用紀錄：[`docs/AI_USAGE_LOG.md`](docs/AI_USAGE_LOG.md)
- Review 報告：[`docs/ai_reviews/`](docs/ai_reviews/)
- Benchmark 結果：[`docs/results/`](docs/results/)
