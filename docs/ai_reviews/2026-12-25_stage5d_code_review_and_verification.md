# Stage 5D Code Review 與 Stage 5D-3 唯讀驗證報告

- **日期**：2026-12-25
- **範圍**：Stage 5D 兩次唯讀檢查彙整
  - 第一次（獨立 Code Review）：`datasets/{base,mvtec,dummy}.py`、`models/{base,dummy}.py`、`engine.py`、`tests/{test_mvtec_dataset,test_models,test_engine}.py`
  - 第二次（Stage 5D-3 最終驗證）：`datasets/{dummy,mvtec}.py`、`models/dummy.py`、`engine.py`、`tests/test_engine.py`
- **方式**：純唯讀分析，未修改程式碼、未執行測試

---

## 1. Overall Assessment

- **Stage 5D 獨立 Code Review**：**PASS WITH CONCERNS**
- **Stage 5D-3 最終驗證**：核心串流架構與例外吞噬問題已修復，但仍遺留 **Dummy dtype 不一致** 與 **缺少決定性 Global Metrics 測試** 兩項中度問題，建議修正後再進入 PatchCore / PaDiM。

---

## 2. 已確認通過 / 已修復項目

- **MVTec Lazy Batch Loading**：`MVTecDatasetAdapter.iter_train_batches()` / `iter_test_batches()`（`mvtec.py:153-222`）使用 `yield` 逐批解碼、`with Image.open(...)` 關檔，圖片/label/mask 順序一致，尾批切片正確。
- **無 Data Leakage**：`engine.py:94, 135` 僅將影像傳入 `model.predict()`。
- **Model 介面相容**：`BaseModel` 保留 `fit()` / `predict()`，`fit_batches()` 為選用介面；`DummyModel.fit_batches()` 逐批消耗 generator；`LegacyModel` fallback 仍可用。
- **Global Metrics 時機**：於所有 test batches 結束並 `np.concatenate` 後才計算 4 項指標（`engine.py:166-184`），未對各 batch 指標取平均。
- **Stage 5D-3 已修復**（較第一次 Review）：
  - `engine.py:45-56` 已縮限 `try/except` 範圍，不再吞掉 `fit_batches()` 內部拋出的 `AttributeError` / `NotImplementedError`。
  - `engine.py:96-129` 新增 batch 輸出驗證（型態、key、長度、spatial shape）與空 test generator 拋出 `ValueError`。
  - `tests/test_engine.py` 已補上例外不攔截、空 generator、尾批 `[2, 2, 1]`、輸出長度不符等測試。

---

## 3. 尚未解決的實際問題

| 嚴重度 | 問題 | 檔案與行號 |
|---|---|---|
| Medium | Dummy Train Images 為 `float64`（MVTec 為 `float32`） | `src/benchmark/datasets/dummy.py:55` |
| Medium | Dummy `gt_masks` 為 `int64`（MVTec 為 `uint8`） | `src/benchmark/datasets/dummy.py:75, 81, 90` |
| Medium | DummyModel `image_scores` / `anomaly_maps` 為 `float64`（非 `float32`） | `src/benchmark/models/dummy.py:78, 81` |
| Medium | `tests/test_engine.py` 缺少決定性「Global Metrics ≠ Batch-Averaged Metrics」測試（`test_evaluation_engine_batch_pipeline` 使用隨機分數且只跑 1 個 batch） | `tests/test_engine.py:43-66` |
| Medium | `BaseDatasetAdapter` 將 `iter_*_batches` 設為 `@abstractmethod`，與 Engine fallback 設計矛盾 | `src/benchmark/datasets/base.py:33-60` |
| Minor | `DummyDatasetAdapter.iter_*_batches` 先呼叫 `get_*_data()` 再切 slice，非真 lazy | `src/benchmark/datasets/dummy.py:23-45` |
| Minor | `batch_size` 驗證未排除 `bool`；`EvaluationEngine.__init__` 未驗證 `batch_size` | `mvtec.py:158, 179`、`dummy.py:27, 37`、`engine.py:23-26` |
| Minor | `mvtec.py` 未使用之 `split` 參數、保留 `self._raw_samples`、舊 array 方法未用 `with Image.open` | `mvtec.py:14, 29, 101, 121, 131` |
| Minor | `datasets/base.py` 重複 `pass`、`models/base.py` 未使用 `Union`、回傳型態標註 `Any` | `datasets/base.py:32, 34, 47, 60-61`、`models/base.py:3, 25` |

---

## 4. 潛在風險與 16GB CPU RAM 評估

- **空 batch 邊界**：`engine.py:90-92` 的 `batch_count += 1` 位於跳過空 batch 之前；若 generator 僅 yield 一次空 batch，仍會繞過 `batch_count == 0` 並進入 `else:`（`engine.py:171-175`）產生 1D `(0,)` 陣列。
- **計時口徑**：`training_time` / `inference_time` 包含磁碟 I/O、解碼與縮放時間（`engine.py:42-64, 67-162`）。
- **16GB CPU RAM（不將 RTX 5090 VRAM 當 RAM）**：
  - 訓練原始影像逐批載入後，`1024×1024, batch_size=32` 單批約 `384 MiB`（較全量載入下降約 9×），`gt_masks` 改 `uint8` 省 8×。
  - 但推論階段仍會累積全部 `anomaly_maps` / `gt_masks` 後執行 `np.concatenate`（`engine.py:166-179`，全部 concat 完才 `del all_*`）：`N_test=160` 時 `1024×1024` 峰值約 `1.56 GiB`（`float32`）~ `2.81 GiB`（`float64`），尚不含全域 pixel metrics 的排序/flatten 記憶體與模型特徵庫。
  - `224×224` / `256×256` 下僅約 `77–180 MiB`，在 16GB RAM 環境安全。

---

## 5. 建議下一步

1. 將 `dummy.py` 與 `models/dummy.py` 的 dtype 對齊為 `float32`（images / scores / anomaly maps）與 `uint8`（GT masks）。
2. 在 `tests/test_engine.py` 補一個決定性多 batch 測試，驗證 Global AUROC/AP 與 batch 平均不同。
3. 視需要處理 `BaseDatasetAdapter` `@abstractmethod` 與 `engine.py` 空 batch 順序 / 逐項 `del`。
4. 進入 PatchCore / PaDiM 時預設使用 `img_size=(224, 224)` 或 `(256, 256)` 並輸出 `np.float32`。

## Resolution Status

| Finding | Status | Current result |
|---|---|---|
| Dummy dtype 與 global metrics test | Addressed | 後續 CLI/Engine tests 已補強 dtype 與 global metrics coverage |
| Engine memory、abstract interface 與 fallback 邊界 | Pending | 後續 Stage 10/12 reviews 仍發現全量累積與介面風險 |
## Resolution Status — Current (2026-12-27)

| Finding | Status | Evidence |
|---|---|---|
| Dummy dtype and global metrics coverage | Done | Current full pytest run: 116 passed. |
| Engine memory/fallback concerns | Accepted limitation | Batch paths are tested, but full prediction accumulation and fallback behavior remain known limitations. |
