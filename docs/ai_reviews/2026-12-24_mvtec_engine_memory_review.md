# Code Review：MVTec Dataset Adapter 與 Evaluation Engine 記憶體與介面風險

- **日期**：2026-12-24
- **範圍**：`src/benchmark/datasets/mvtec.py`、`src/benchmark/engine.py`（唯讀分析，未修改程式碼、未執行測試）
- **目標**：評估 RTX 3060 Laptop（6GB VRAM）重現實驗的記憶體風險

---

## 1. 回傳型態

| 方法 | 型態 | Shape | Dtype | 說明 |
|---|---|---|---|---|
| `get_train_data()` (`mvtec.py:82-97`) | `np.ndarray` | `(N_train, H, W, 3)` | `np.float32` | RGB、`[0.0, 1.0]` |
| `get_test_data()` (`mvtec.py:99-143`) | `Tuple[np.ndarray, np.ndarray, np.ndarray]` | `(N_test, H, W, 3)`<br>`(N_test,)`<br>`(N_test, H, W)` | `np.float32`<br>`np.int64`<br>`np.int64` | 影像 `[0.0, 1.0]`；label / mask 為 `{0, 1}`。mask 用 `int64` 為 `uint8` 的 **8 倍** |

---

## 2. 資料載入時機

- `__init__` (`mvtec.py:14-32`) 僅讀取 `samples.json` 並檢查檔案存在，**不解碼圖片**；但會長期保留完整的 `self._raw_samples`。
- `get_train_data()` / `get_test_data()` 雖註解為 lazy loading，實際上是**延後的一次性全量載入（deferred eager loading）**：呼叫時以迴圈一次載入該 split 全部圖片與 masks 進 Python `list`，再以 `np.array(...)` 複製成連續陣列。
- `Image.open(...)` 未使用 `with` context manager。
- `EvaluationEngine.run()` (`engine.py:41, 50`) 依序將完整 `train_data` 與 `test_images` 一次交給 `model.fit()` 與 `model.predict()`。

---

## 3. 峰值記憶體風險

- **VRAM（6GB）風險**：這兩支檔案本身無 PyTorch/CUDA 操作，但介面將完整 `np.ndarray` 一次傳入 `model.fit()` / `model.predict()`，沒有 `batch_size` / iterator 契約；若下游模型未自行做 mini-batching 而直接整包搬上 GPU，原圖解析度下容易 OOM。
- **RAM 雙倍峰值**：`mvtec.py` 建構 `np.array(images/masks, ...)` 時，`list` 與新配置陣列同時存在，峰值約 **2×**（`get_test_data()` 同時轉換三者）。
- **未釋放參照**：`engine.py` 在 `fit()` 後未釋放 `train_data`、在 `predict()` 後未釋放 `test_images`，指標計算階段同時持有 `train_data` + `test_images` + `gt_masks` + `anomaly_maps`。
- **原圖量級估算**（假設 `N_train=300, N_test=100`）：
  - `1024×1024`：`train_data` ~3.52 GiB（載入峰值 ~7.03 GiB）；`get_test_data()` 執行中含存活的 `train_data` 總峰值 ~7.42 GiB（`gt_masks` 佔 ~0.78 GiB，若改 `uint8` 僅 ~0.10 GiB）。
  - `256×256`：`train_data` ~225 MiB；`get_test_data()` 執行中含存活的 `train_data` 總峰值 ~475 MiB。
  - `224×224`：`train_data` ~172 MiB；`get_test_data()` 執行中含存活的 `train_data` 總峰值 ~372 MiB。

---

## 4. 阻斷整合的介面問題

- `MVTecDatasetAdapter` 單一實例只能綁定單一 `split`（`"train"` 或 `"test"`），呼叫另一 split 會直接拋出 `ValueError`（`mvtec.py:86-87, 107-108`）。
- `EvaluationEngine` 僅接受單一 `dataset` 並在 `run()` 同時呼叫 `get_train_data()` 與 `get_test_data()`（`engine.py:41, 50`），兩者目前無法直接串接。

---

## 5. 建議方向（尚未修改）

1. 統一 `MVTecDatasetAdapter` 與 `EvaluationEngine` 的 split 介面。
2. `gt_masks` 改用 `uint8`；`mvtec.py` 預先配置陣列並釋放 `self._raw_samples`。
3. `engine.py` 在 `fit()` / `predict()` 後釋放不再使用的 `train_data` / `test_images`。
4. 規定模型 `fit()` / `predict()` 需支援內部 mini-batching（或改用 batch iterator / `Dataset` 介面）。

## Resolution Status

| Finding | Status | Current result |
|---|---|---|
| Dataset / Engine 改為 iterator 路徑 | Partially addressed | CLI 已使用 batch iterators |
| 全量 arrays 與 concatenate memory peak | Pending | Stage 10/12 review 確認仍存在 |
| 模型 embedding 線性記憶體 | Pending | PatchCore / PaDiM 仍保留全量 embeddings |
## Resolution Status — Current (2026-12-27)

| Finding | Status | Evidence |
|---|---|---|
| Dataset/engine batch iterators | Done | Current implementation uses batch iterators and the full suite passes 116 tests. |
| Full prediction-array concatenation memory peak | Accepted limitation | src/benchmark/engine.py still concatenates global prediction arrays; this remains documented and was not changed in this status update. |
| PatchCore/PaDiM embedding memory | Accepted limitation | All 15 categories for both models completed on the current 6 GB GPU; no peak-memory profiling was performed. |
