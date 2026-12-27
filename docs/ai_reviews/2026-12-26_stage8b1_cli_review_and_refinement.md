# Stage 8B-1 CLI Code Review 與 Stage 8B-1R 修正紀錄

- **日期**：2026-12-26
- **工具**：Antigravity
- **範圍**：`scripts/run_benchmark.py`、`src/benchmark/datasets/{base,mvtec}.py`、`tests/test_cli.py`、`tests/test_mvtec_dataset.py`

---

## 1. Stage 8B-1 唯讀 Code Review 摘要

### 8 項重點結論
1. **`argparse` 參數與預設值**：核心參數齊全，但缺少數值/範圍/裝置驗證；`--dataset-root` 寫死 Windows 本機路徑（`D:\datasets\mvtec-ad`），且未讀取 `configs/default.yaml`。
2. **參數傳遞**：`--dataset-root`、`--category`、`--image-size`、`--batch-size`、`--backbone`、`--sampling-ratio`、`--num-neighbors`、`--device` 均有正確傳遞；`--model dummy` 時不會提示 PatchCore 專屬參數未生效。
3. **Adapter 對應**：`patchcore` 使用 `PatchCoreAdapter`、`dummy` 使用 `DummyModel`，對應正確。
4. **`--device` 控制**：`PatchCoreAdapter` 確有將模型、`mean`/`std`、tensor 與 `memory_bank` 移至 `self.device`，但 CLI 缺少可用性驗證、`gpu_name` 只比對 `device == "cuda"` 且寫死 index `0`，且 `DummyModel` 在 CUDA 可用時會誤記為 CUDA。
5. **`--dataset-root` / `--output-dir`**：程式端有生效，但測試未斷言 `MockDataset` 收到的參數、也未驗證 JSON 檔與內容。
6. **`EvaluationEngine` → `save_experiment_results()`**：6 個指標/計時鍵完全一致。
7. **其他問題**：未使用匯入（`sys`、`numpy`）、死碼（冗餘 `.lower()` 與不可觸及 `else`）、直接存取 `dataset._train_samples` / `_test_samples` 私有屬性、與 `scripts/run_transistor_smoke_test.py` 程式碼重複、缺少直接執行腳本時的 `src/` 路徑設定。
8. **測試涵蓋率**：`test_cli.py` 的 `MockDataset` 使用 `"image_path"`（非真實 schema 的 `"filepath"`）、anomaly sample 的 GT Mask 全為 0（導致 `pixel_auroc` 為 `nan`）、docstring 有無跳脫 `\ ` 警告，且缺乏 PatchCore 分支、參數傳遞、JSON/CSV 內容與非法參數/CUDA 不可用測試。

---

## 2. Stage 8B-1R 已完成修正

| 項目 | 修改檔案 | 說明 |
|---|---|---|
| Dummy Device Metadata 修正 | `scripts/run_benchmark.py` | 新增 `resolve_device()`；當 `model == "dummy"` 時即使 CUDA 可用，仍強制記錄實際執行裝置 `device="cpu"`、`gpu_name=None`，並印出提示。 |
| CLI 參數驗證與 `cuda:N` 支援 | `scripts/run_benchmark.py` | 驗證 `--batch-size > 0`、`--image-size` 各維 `> 0`、`--num-neighbors > 0`、`0.0 < --sampling-ratio <= 1.0`（含阻擋 `nan`）；驗證 `--device` 格式（`cpu`、`cuda`、`cuda:N`），指定 CUDA 不可用時拋出 `RuntimeError`、index 超出範圍時拋出 `ValueError`，並依 index 取得正確 `gpu_name`。 |
| 公開 Dataset 統計介面 | `src/benchmark/datasets/base.py`、`src/benchmark/datasets/mvtec.py`、`scripts/run_benchmark.py` | 於 `BaseDatasetAdapter` 新增選用方法 `get_summary()`（預設回傳 `None`，維持既有子類別相容），於 `MVTecDatasetAdapter` 實作回傳 `train_samples` / `test_samples` / `test_normal` / `test_anomaly`；CLI 改呼叫 `dataset.get_summary()`，不再存取私有屬性。 |
| 清理未使用匯入、死碼與 warning | `scripts/run_benchmark.py`、`tests/test_cli.py` | 移除未使用的 `import sys`、`import numpy as np`、冗餘 `.lower()` 與不可達 `else`；型別註記改為 `Optional[Sequence[str]]`；補印 PatchCore `num_neighbors`；修正 `tests/test_cli.py` docstring 反斜線跳脫。 |
| Mock Dataset 與測試強化 | `tests/test_cli.py`、`tests/test_mvtec_dataset.py` | `MockMVTecDataset` 繼承 `BaseDatasetAdapter`、改用 `"filepath"` schema、實作 `get_summary()`、對 anomaly sample 產生非全零 GT Mask 並記錄傳入參數；新增非法參數（16 組）、CUDA 不可用、`cuda:N` index 解析、Dummy CPU metadata、Mocked PatchCore 參數傳遞、JSON/CSV 輸出內容驗證及 `MVTecDatasetAdapter.get_summary()` 斷言。 |

---

## 3. 驗證結果

- **環境**：Conda `mvtec-benchmark`（Python 3.11.18, pytest 9.2.0），執行時設定 `PYTHONPATH=.;src`。
- **目標測試**：`python -m pytest tests/test_cli.py tests/test_mvtec_dataset.py -v` → **32 passed, 2 warnings**（2 個警告皆來自第三方套件 `timm` / `anomalib` 的 `FutureWarning`，無本專案程式警告）。
- **完整測試**：`python -m pytest -v` → **75 passed, 2 warnings**（原本 52 項非 CLI 測試全數通過無退步，`tests/test_cli.py` 由 4 項擴充至 23 項全數通過）。
- **既有實驗結果**：未變更 `outputs/results/` 下既有 PatchCore 實驗 JSON/CSV。

---

## 4. 尚存問題與本次暫不處理項目

1. **尚未執行真實 GPU 的 PatchCore CLI 驗證**：本次 PatchCore CLI 分支僅透過 Mock 驗證參數傳遞與輸出格式，不可視為已完成真實權重載入與 GPU 端對端驗證。
2. **`scripts/run_benchmark.py` 直接執行時的 `sys.path` 風險**：因專案根目錄無 `pyproject.toml` / `setup.py`，執行時仍需 `PYTHONPATH=.;src` 或 editable install。
3. **本次暫不處理**：
   - 未重構 `scripts/run_transistor_smoke_test.py`（重複程式碼仍存在）。
   - 未新增 `--layers`、`--no-pretrained`、`--seed`、`--config` 等 CLI 參數，且未讀取 `configs/default.yaml`。
   - `--dataset-root` 預設值仍為 `r"D:\datasets\mvtec-ad"`（跨平台可攜性待後續處理）。
   - `--model dummy` 時未特別警告 PatchCore 專屬參數被忽略。
   - 未修改 `EvaluationEngine` 核心架構與 `PatchCoreAdapter.fit()` 內部寫死的 `batch_size = 32` fallback。

## Resolution Status

| Finding | Status | Current result |
|---|---|---|
| CLI 驗證、device metadata、dataset summary 與測試缺口 | Addressed | Stage 8B-1R 已完成對應修正與測試 |
| 真實 GPU CLI、跨平台預設路徑與 Engine memory | Pending | 報告已列為後續工作，Stage 12 仍未完成 batch readiness |
## Resolution Status — Current (2026-12-27)

| Finding | Status | Evidence |
|---|---|---|
| CLI device metadata, dataset summary, and validation | Done | Source checks are covered by the full 116-test suite. |
| Real GPU CLI E2E | Done | `docs/results/all_runs.csv` contains 30 records with `device=cuda` and `gpu=NVIDIA GeForce RTX 3060 Laptop GPU`. |
| Peak-memory profiling | Accepted limitation | All 15 categories completed on the current 6 GB GPU, but peak memory was not measured. |
