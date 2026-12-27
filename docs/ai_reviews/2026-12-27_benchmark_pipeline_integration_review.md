# MVTec-AD Benchmark Pipeline Integration Review

日期：2026-12-27  
範圍：目前未提交變更與相關現有資料流  
限制：唯讀分析，未修改程式碼，未執行完整 Benchmark

## 審查結論

目前不能由一次 Benchmark 執行同時可靠產生 CSV、JSON、Metrics 圖表、Runtime 圖表與 Anomaly Heatmap。CLI、EvaluationEngine、Exporter 與兩個 Visualization 入口仍是分離流程，熱圖腳本會重新 fit 與 inference，也沒有穩定的 `run_id` 將所有輸出綁定到同一次實驗。

## 發現

### [P1] EvaluationEngine 不會對外提供 per-image anomaly maps

檔案：`src/benchmark/engine.py:190-200`

`EvaluationEngine.run()` 會逐批驗證並串接 anomaly maps，計算 pixel metrics 後刪除全量陣列，回傳值只包含四項 metrics 與兩項 timing。模型確實在內部產生完整 maps，但 CLI、Exporter 和 Visualization 無法取得這些結果，因此不能共用同一次推論。

最小修改方案是讓結果物件以明確的可控介面暴露 per-image maps，或提供逐批 callback / sink。若完整 maps 不應常駐記憶體，應讓 callback 只接收熱圖所需的樣本與 metadata。

### [P1] Anomaly visualization 會重新執行模型

檔案：`scripts/visualize_anomalies.py:129-158`

腳本自行呼叫 `model.fit_batches()`，再對所有 test batches 呼叫 `model.predict()`。它沒有接收 `run_benchmark.py` 或 `EvaluationEngine.run()` 的輸出，所以同一個 benchmark 若產生 heatmap，模型會再次 fit/inference。PatchCore 的 coreset 或其他隨機狀態可能造成第二次結果與 CSV/JSON metrics 不一致。

最小修改方案是由一次 benchmark 建立共享 run context，將推論結果或逐批 callback 傳給 heatmap renderer，移除這個獨立的 fit/inference 路徑。

### [P1] 統一 CLI 沒有產生 Metrics、Runtime 與 Heatmap 圖表

檔案：`scripts/run_benchmark.py:212-226`

`run_benchmark.py` 只執行 `EvaluationEngine.run()` 與 `save_experiment_results()`，之後列印結果並結束。`visualize_results.py` 與 `visualize_anomalies.py` 都是獨立 CLI，故一次 benchmark 執行不會完成使用者要求的所有輸出。

最小修改方案是在同一個 CLI 流程中完成一次推論，先寫入 JSON/CSV，再把相同 run context 傳給 metrics/runtime chart 與 heatmap 輸出。

### [P1] 缺少穩定 run_id，輸出無法可靠對應

檔案：`src/benchmark/utils/exporter.py:37-54`、`scripts/visualize_results.py:111-123`、`scripts/visualize_anomalies.py:179-188`

Exporter 只產生 timestamp。CSV 與 JSON 會在同一次呼叫中共享該 timestamp，但沒有明確 `run_id`。統計圖依 model/category 篩選並按 timestamp 排序建立 Run 標籤，熱圖檔名只含 model、category 與 sample index，沒有指向某一筆 CSV/JSON 的鍵。多次相同模型與類別的執行後，無法可靠確認熱圖與統計圖是否來自同一次實驗。

最小修改方案是在 benchmark 開始時建立唯一 `run_id`，寫入 JSON、CSV、圖表 metadata 與 heatmap 路徑或檔名，所有下游模組都接收同一值。

### [P1] 熱圖流程會保存並複製整個測試集

檔案：`scripts/visualize_anomalies.py:134-159`

雖然腳本以 batch iterator 讀取資料，但它把所有 images、masks、scores 與 maps 放入 list，接著用 `np.concatenate` 建立第二份完整陣列。高解析度測試集會造成大量 RAM 使用，batch size 只限制單次模型輸入，不能限制整體峰值。

`EvaluationEngine` 也在 `src/benchmark/engine.py:69-73` 累積所有批次，並在 `src/benchmark/engine.py:169-181` 同時持有批次列表與 concatenate 後的全量陣列。這會放大一次 benchmark 的記憶體峰值。

最小修改方案是串流計算必要 metrics，或把熱圖選樣、全域 normalization bounds 與必要樣本直接寫入暫存結果，避免保存完整影像與 maps。若 metrics 實作必須取得全量陣列，至少應避免同時保留 list 與 concatenate 後的副本。

## 最小整合方案

### 必要修改

1. 在統一 CLI 開始時建立 `run_id` 與共享 run context。
2. 擴充 EvaluationEngine 的結果介面，提供 per-image maps 的逐批消費方式，避免熱圖重新 inference。
3. 將 Exporter、Metrics/Runtime visualization 和 Heatmap renderer 接到同一個 run context。
4. 將 `run_id` 寫入 JSON、CSV、圖表與 heatmap 輸出。
5. 移除熱圖腳本自行 fit/inference 的重複資料流，並避免累積整個測試集。

### 可延後項目

1. 將完整 per-image maps 持久化為獨立檔案，供之後重畫熱圖使用。
2. 改善 PatchCore memory bank 的分段或磁碟卸載策略。
3. 調整圖表輸出目錄與標籤格式。

## 驗證狀態

本次只讀取程式碼與未提交檔案進行資料流分析，未修改程式碼，未執行測試，也未執行完整 Benchmark。

## Resolution Status

| Finding | Status | Verification |
|---|---|---|
| EvaluationEngine 未提供可控的 per-image maps 介面 | Pending | 尚未改為串流 callback 或選樣 sink |
| Heatmap 存在重複 inference 路徑 | Pending | 獨立 `visualize_anomalies.py` 仍可自行 fit/predict |
| CLI 未統一產生全部輸出 | Pending | 沒有 run-level output manifest |
| 缺少穩定 run_id 關聯所有輸出 | Pending | Charts 仍未依 run_id 篩選，Heatmap 仍使用截短識別字 |
| Visualization 保存完整測試集 | Pending | Engine 仍會累積並 concatenate 全量 arrays |
## Resolution Status — Current (2026-12-27)

| Finding | Status | Evidence |
|---|---|---|
| Per-image maps and same-inference heatmaps | Done | run_benchmark.py calls engine.run(return_predictions=True) for visualization; the full suite passes 116 tests. |
| Unified CLI/export and shared run_id | Done | Export receives run_id; heatmaps use the same run-id prefix. |
| Chart run isolation | Accepted limitation | Metrics/runtime chart filenames still omit run_id and can be overwritten by reruns. |
| Visualization memory | Accepted limitation | The engine retains complete prediction arrays when visualization is enabled. |
