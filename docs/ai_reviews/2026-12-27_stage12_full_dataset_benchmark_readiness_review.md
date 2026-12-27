# Stage 12：Full Dataset Benchmark Execution Readiness Review

日期：2026-12-27  
範圍：目前 MVTec-AD Benchmark Pipeline 的實際程式碼與輸出資料流  
限制：唯讀檢查，未修改程式碼，未執行完整或 GPU Benchmark

## 最終判定

FAIL

目前 CLI 只能執行單一 model 與單一 category。Repository 沒有 15 類別 × 2 模型的 Batch Runner，也沒有失敗後繼續、成功項目跳過、失敗項目續跑、批次狀態 manifest 或 30 組完整性檢查。

## 主要發現

### Major：沒有 Batch Runner

`scripts/run_benchmark.py:83-164` 只接受單一 `--model` 與單一 `--category`。`main()` 在 `scripts/run_benchmark.py:175-348` 只建立一個 Dataset、一個 Model 並執行一次 Engine。沒有實驗矩陣、批次控制器或批次完成狀態。

### Major：單一實驗失敗時沒有結構化記錄與繼續機制

`scripts/run_benchmark.py:175-348` 沒有對 Dataset、Model、Engine、Exporter 或 Visualization 加入 per-experiment exception handling。任何資料缺失、CUDA/VRAM 錯誤或圖表錯誤都會中止該次程序，沒有寫入失敗原因或繼續後續組合的機制。

### Major：沒有 skip-success 或 resume 判定

`scripts/run_benchmark.py:266` 每次執行都產生新的 UUID。程式沒有 deterministic experiment key、success manifest、completion marker 或 resume lookup，因此不能避免重複執行成功的 model/category/config，也不能可靠續跑失敗項目。

### Major：Charts 沒有依 run_id 保存或篩選

`scripts/run_benchmark.py:342-344` 呼叫 `generate_visualizations()` 時沒有傳入 run_id。`scripts/visualize_results.py:105-123` 只依 model/category 篩選整個 CSV，`scripts/visualize_results.py:284-286` 使用固定檔名。相同 model/category 重跑時，圖表會混入歷史紀錄並覆蓋先前圖檔。

### Major：Visualization 會保存完整測試集

`src/benchmark/engine.py:72`、`src/benchmark/engine.py:174-211` 在 visualization 模式保存所有 images、labels、masks、scores 與 anomaly maps，再由 `scripts/run_benchmark.py:263-275` 最後選取展示樣本。Batch size 不能限制這些全量 arrays 的 RAM 峰值。

### Minor：Heatmap 只使用 run_id 前 8 碼

`scripts/run_benchmark.py:310` 以 `run_id[:8]` 建立 Heatmap 目錄，圖檔名稱本身沒有 run_id。這使輸出依賴截短識別字，單獨搬移圖檔後也無法辨識完整 run。

### Major：沒有 30 組完整性彙整

`scripts/summarize_results.py:5-126` 可以讀取並列印 CSV，但不檢查預期的 15 categories × 2 models、不列出缺失或失敗組合，也不產生完成矩陣。

### 既有架構限制：模型 embedding 線性記憶體使用

`src/benchmark/models/patchcore.py:92-114` 將所有 training embeddings 放入 `embedding_store` 後再合併。`src/benchmark/models/padim.py:88-103` 將所有 embeddings 放入 `memory_bank` 後再估計 Gaussian。這是模型與目前 API 的既有限制，不是 Batch Runner 新增的重複 fit 問題，但需要在批次執行前納入 VRAM/RAM 風險評估。

## 批次執行前必須修正

1. 新增正式 Batch Runner，固定 2 models × 15 categories 的實驗矩陣。
2. 建立 per-experiment manifest，記錄 `experiment_key`、`run_id`、status、timestamps、輸出路徑與錯誤原因。
3. 對每個 experiment 捕捉例外並繼續後續組合。
4. 使用 deterministic experiment key 判斷已成功項目，支援 skip-success 與 failed resume。
5. 讓 Charts 與 Heatmaps 使用完整 run_id 並輸出到 run-isolated 目錄。
6. 避免 visualization 模式保存完整測試集，至少降低全量 list 與 concatenate 副本。
7. 完成後檢查 `successful + failed + skipped == 30`，並輸出缺失與失敗清單。

## 最小修改方案

建議新增 `scripts/run_batch_benchmark.py`，以固定 model/category 清單逐一呼叫現有 runner。每個組合建立 canonical config hash 作為 `experiment_key`，每次 attempt 建立完整 UUID `run_id`。Batch Runner 以 `try/except` 隔離單一 experiment，寫入 JSONL manifest，成功且所有輸出存在時跳過，失敗或中斷項目重新執行。

每次 run 的圖表與 Heatmap 應輸出到 `outputs/runs/{run_id}/`，總表仍可追加到 `outputs/results/benchmark_summary.csv`。批次結束後再產生 all-results CSV、model/category matrix、missing list 與 failed list。

## 預期輸出結構

```text
outputs/
├── batch_manifest.jsonl
├── runs/
│   └── {run_id}/
│       ├── result.json
│       ├── metrics.png
│       ├── runtime.png
│       ├── status.json
│       └── heatmaps/
├── results/
│   └── benchmark_summary.csv
└── summary/
    ├── all_results.csv
    ├── model_category_matrix.csv
    ├── failed_experiments.json
    └── missing_experiments.json
```

## 驗證狀態

本次以程式碼呼叫關係為主要依據，未相信 PROJECT_STATUS、AI_USAGE_LOG 或完成報告。未修改任何檔案，也未執行完整或 GPU Benchmark。

## Resolution Status

| Finding | Status | Verification |
|---|---|---|
| 沒有 15 類別 × 2 模型 Batch Runner | Pending | 尚未新增批次執行器 |
| 沒有 failure continuation、skip-success、resume | Pending | 尚未建立 batch manifest 或 deterministic experiment key |
| Charts / Heatmaps 沒有完整 run-isolation | Pending | 尚未改為 run-specific output directory |
| Visualization 與模型 embeddings 有記憶體風險 | Pending | 尚未完成串流選樣或 memory profiling |
| 沒有 30 組完整性彙整 | Pending | 尚未輸出 missing/failed matrix |
## Resolution Status — Current (2026-12-27)

| Finding | Status | Evidence |
|---|---|---|
| Batch runner execution, failure continuation, skip, force, summary-only, and aggregation | Done | Source inspection and batch tests are covered by the full 116-test suite. |
| Missing experiment manifest/experiment_key and outputs/runs layout | Accepted limitation | The implemented contract uses latest valid JSON under outputs/full/results; the alternative manifest/run layout was not adopted. |
| Chart/heatmap run isolation | Accepted limitation | Heatmaps use category/run-id-prefix directories; chart filenames still omit run_id. |
| Visualization memory | Accepted limitation | Visualization retains complete test predictions for rendering. |
| 30 result rows and real GPU execution | Done | `docs/results/all_runs.csv` has 30 rows, 15 PatchCore and 15 PaDiM; every row has `device=cuda`, `gpu=NVIDIA GeForce RTX 3060 Laptop GPU`, and matching `run_id` with `model_category_matrix.csv`. |
| Download from an empty directory | Pending | The fixed revision and verifier are present, but no from-zero full download execution evidence is recorded. |
