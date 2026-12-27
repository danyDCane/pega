# MVTec-AD Dataset Generalization Audit — 第二階段獨立唯讀 Review

- **日期**：2026-12-26（歸檔日期：2026-12-27）
- **工具**：Antigravity
- **方式**：嚴格唯讀程式碼審查與 `D:\datasets\mvtec-ad\samples.json` 全資料集盤點（5,354 張影像、1,258 張異常遮罩）；未修改任何程式碼或實驗結果、未執行模型實驗。
- **整體判定**：**PASS WITH ISSUES**

*註：審查時 `docs/` 目錄內未找到獨立的第一階段 Audit 文件，因此以下直接針對 7 項待核對結論逐一以實際程式碼與資料證據驗證。*

---

## 1. 逐項證據核對

### 1.1 `PatchCoreAdapter.fit()` / `fit_batches()` 是否每次清空舊 `embedding_store` 與 `memory_bank`
- **判定**：部分已由程式碼證明；若原 Audit 宣稱「兩者都在訓練開頭清空」，則**原 Audit 判斷有誤**。
- **證據**：
  - `embedding_store` 在訓練開頭與 `torch.cat` 後皆會重設為 `[]`：`src/benchmark/models/patchcore.py:L59, L78`（`fit()`）、`L91, L103`（`fit_batches()`）。
  - `memory_bank` **未在訓練開頭清空**，而是在訓練成功完成後直接覆寫：`src/benchmark/models/patchcore.py:L83-L85`（`fit()`）、`L108-L110`（`fit_batches()`）。
  - Anomalib `PatchcoreModel.forward()`（`site-packages/anomalib/models/image/patchcore/torch_model.py`）在 `self.training == True` 時僅附加 `embedding_store` 並提前回傳，不會混用舊 `memory_bank`。
  - CLI 每次執行皆建立新的 `PatchCoreAdapter` 實例：`scripts/run_benchmark.py:L183-L190`。
- **邊界問題**：若同一 `PatchCoreAdapter` 實例在 `fit()` / `fit_batches()` 中途拋出例外（如 `L74` / `L99` 的空 embedding `ValueError` 或 OOM），舊類別的 `memory_bank` 會殘留在物件上。

### 1.2 `EvaluationEngine` 是否確實使用 `iter_train_batches()` / `iter_test_batches()`
- **判定**：**已由程式碼證明（I/O 載入端確實逐批進行）**；若原 Audit 宣稱「全流程無全域記憶體累積」，則**不精確**。
- **證據**：
  - 訓練路徑：`src/benchmark/engine.py:L45-L55` 檢查 `has_fit_batches` 與 `has_iter_train` 後呼叫 `dataset.iter_train_batches(batch_size=self.batch_size)` → `model.fit_batches(train_batches)`。
  - `MVTecDatasetAdapter` 覆寫 `iter_train_batches()`（`src/benchmark/datasets/mvtec.py:L165`）與 `iter_test_batches()`（`L186`）；`PatchCoreAdapter`（`src/benchmark/models/patchcore.py:L89`）與 `DummyModel`（`src/benchmark/models/dummy.py:L22`）皆覆寫 `fit_batches()`。
  - 推論路徑：`src/benchmark/engine.py:L72-L86` 逐批迭代 `iter_test_batches()`。
- **邊界問題**：
  - 推論階段仍會將所有 test batch 的 `anomaly_maps`、`gt_masks` 累積於記憶體 list，最後 `np.concatenate` 才釋放：`src/benchmark/engine.py:L124-L127, L167-L178`。
  - `PatchCoreAdapter.fit_batches()` 仍會在 `embedding_store` 累積所有訓練 batch 特徵再執行 `torch.cat`：`src/benchmark/models/patchcore.py:L91-L102`。

### 1.3 CLI 執行不同 `--category` 是否能正確傳遞至 Dataset Adapter
- **判定**：**已由程式碼證明（傳遞路徑正確）**；多類別真實 CLI 端對端執行屬**建議後續實驗驗證**。
- **證據**：
  - `--category` 定義（預設 `"transistor"`）：`scripts/run_benchmark.py:L85-L89`。
  - 傳入 `MVTecDatasetAdapter(..., category=parsed_args.category, ...)`：`scripts/run_benchmark.py:L163-L167`。
  - 傳入 `save_experiment_results(..., category=parsed_args.category, ...)`：`scripts/run_benchmark.py:L215-L224`。
  - `MVTecDatasetAdapter` 依 `cat_label != self.category` 篩選樣本：`src/benchmark/datasets/mvtec.py:L16, L37-L40`。
  - `tests/test_cli.py` 已用 Mock 驗證 `"dummy_cat"` 與 `"bottle"` 的傳遞；真實 CLI 執行目前僅有 `transistor`。

### 1.4 不同 category 的 ground truth masks 是否能正確載入及計算 Pixel AUROC / AP
- **判定**：**已由程式碼與全資料集唯讀掃描證明**；縮放對微小瑕疵的指標影響屬**建議後續實驗驗證**。
- **程式碼證據**：
  - `src/benchmark/datasets/mvtec.py:L208-L226`：讀取 `mask_path` → `.convert("L")` → `NEAREST` resize → `(mask_np > 127).astype(np.uint8)` 並檢查與影像尺寸一致；`good` 樣本產生全零 `uint8` mask。
  - `src/benchmark/engine.py:L117-L127, L181-L184`：驗證空間尺寸並計算全域 Pixel AUROC / AP。
  - `src/benchmark/metrics/eval_metrics.py:L103-L135`：驗證 3D 維度、shape、finite 與 `{0, 1}` 二元值後 flatten 計算。
- **全資料集實測（全 1,258 張異常遮罩）**：
  - `missing_mask = 0`、`good_with_mask = 0`、`mask_size_mismatch = 0`、`non_binary_mask_samples = 0`
  - 全部遮罩 mode 均為 `'L'`，像素值皆嚴格屬於 `{0, 255}`，尺寸與對應原圖完全一致。
- **待驗證風險**：原生 `700×700 ~ 1024×1024` 經 `NEAREST` 縮小至 `224×224` 時，極細微瑕疵（如 `screw` / `grid`）有可能因取樣而部分或完全遺失。

### 1.5 所有類別是否都符合目前 preprocessing 的輸入假設
- **判定**：**技術格式相容性已由程式碼與全資料集掃描證明**；灰階轉三通道與低解析度對實際指標的影響屬**推論但尚未驗證／建議後續實驗驗證**。
- **全資料集實測（全 5,354 張影像）**：
  - Image modes：`RGB` **4,141** 張、`L`（灰階）**1,213** 張。
  - 3 個灰階類別：`grid`（train 264 / test 78）、`screw`（320 / 160）、`zipper`（240 / 151）。
  - 所有 15 個類別原生解析度皆為正方形（`700×700`、`800×800`、`840×840`、`900×900`、`1000×1000`、`1024×1024`），無長寬比失真。
- **程式碼證據**：
  - `src/benchmark/datasets/mvtec.py:L180-L184, L200-L204` 統一執行 `.convert("RGB")`，轉為 `(H, W, 3)` `float32` `[0.0, 1.0]`。
  - `src/benchmark/models/patchcore.py:L39-L57` 轉 `(N, 3, H, W)` 並套用 ImageNet `mean`/`std` `(1, 3, 1, 1)`。

### 1.6 `get_train_data()` 是否可能造成 RAM 過高，以及實際 CLI 是否會走這條路徑
- **判定**：**已由程式碼證明實際 CLI 不會呼叫 `get_train_data()`**；「可能造成 RAM 過高」僅在 `img_size=None`（原圖尺寸）且走 array fallback 時成立。
- **證據**：
  - `src/benchmark/datasets/mvtec.py:L108-L120` 將全部訓練影像放入 list 再執行 `np.array(images, dtype=np.float32)`。
  - CLI 固定傳入 `img_size`（`scripts/run_benchmark.py:L109, L144, L166`），且 `EvaluationEngine` 因 batch 介面齊全而走 `fit_batches()`（`src/benchmark/engine.py:L45-L59`）。
  - RAM 估算（以最大類別 `hazelnut`, 391 張 train）：
    - `224×224` `float32`：約 `224.5 MiB`（`np.array()` 瞬間雙份約 `449 MiB`）。
    - `img_size=None`（原生 `1024×1024` `float32`）：約 `4.58 GiB`（`np.array()` 瞬間雙份約 `9.16 GiB`）。
  - CLI 真正的記憶體峰值來源為 `PatchCoreAdapter.fit_batches()` 累積全部訓練 embeddings（`patchcore.py:L91-L102`）與 `EvaluationEngine` 累積全部 test maps/masks（`engine.py:L124-L127`）。

### 1.7 `samples.json` 中 `category`、`filepath`、`mask_path` 欄位結構是否支持 Audit 判斷
- **判定**：**已由實際資料掃描與程式碼完全證明**。
- **全資料集實測（`D:\datasets\mvtec-ad\samples.json`）**：
  - 頂層鍵：`['samples']`（對應 `mvtec.py:L26-L27`）。
  - 總樣本數：`5,354`（`train`: 3,629、`test`: 1,725）；共 15 類別（`bottle`, `cable`, `capsule`, `carpet`, `grid`, `hazelnut`, `leather`, `metal_nut`, `pill`, `screw`, `tile`, `toothbrush`, `transistor`, `wood`, `zipper`）。
  - `category`、`filepath`、`split`、`defect` 缺失數皆為 `0`。
  - `filepath` 全部為相對路徑（`abs_fp = 0`），檔案缺失數 `0`（對應 `mvtec.py:L42-L51`）。
  - `bad_train_defect = 0`、`missing_mask = 0`、`good_with_mask = 0`（對應 `mvtec.py:L53-L71`）。
  - `sample[0]` 欄位：`['_id', 'filepath', 'tags', '_media_type', '_rand', 'category', 'defect', 'split', '_dataset_id']`（`good` 樣本無 `defect_mask`，程式正確以 `if defect_label != "good":` 處理）。

---

## 2. 四分類總結

| 分類 | 項目 |
|---|---|
| **已由程式碼證明** | `embedding_store` 每次訓練前後清空；`EvaluationEngine` I/O 走 `iter_*_batches`；CLI 正確傳遞 `--category` 且不走 `get_train_data()`；mask 載入/二值化/維度驗證與 `eval_metrics` 正確；`samples.json` 全 15 類別欄位/路徑/遮罩完整且 `.convert("RGB")` 支援 3 個灰階類別。 |
| **推論但尚未驗證** | `hazelnut` / `screw` 等較大類別在 `224×224` 以上的實際 RAM/VRAM 峰值；灰階轉三通道套用 ImageNet normalize 的實際表現；`NEAREST` 下採樣對極小瑕疵像素指標的實際影響。 |
| **原 Audit 判斷有誤／需修正表述** | 若原 Audit 宣稱「`memory_bank` 在訓練開頭會清空」→ 不符（僅在成功結束時覆寫，中途例外會殘留舊值）；若宣稱「`EvaluationEngine` 全流程皆無全域累積」→ 不符（仍累積全部 `anomaly_maps`/`gt_masks` 與訓練 `embedding_store`）；若宣稱「CLI 會因 `get_train_data()` 爆 RAM」→ 不符（CLI 不走該路徑，風險主要在 `img_size=None` 原圖尺寸）。 |
| **建議後續實驗驗證** | 抽測困難／灰階／大樣本類別（如 `screw`、`grid`、`hazelnut`、`cable`）驗證 CLI 端對端執行、Pixel AP、耗時與記憶體使用；若未來重用同一 `PatchCoreAdapter` 實例，建議在 `fit()` / `fit_batches()` 開頭重置 `memory_bank`。 |

## Resolution Status

| Finding | Status | Current result |
|---|---|---|
| Dataset schema、mask、category routing 與 iterator path | Addressed / verified | 程式碼與資料集盤點已完成 |
| 大類別 memory、灰階影響與跨類別端對端執行 | Pending | 尚未完成完整 15 類別 benchmark，Stage 12 仍為 FAIL |
## Resolution Status — Current (2026-12-27)

| Finding | Status | Evidence |
|---|---|---|
| Dataset schema, mask, category routing, and iterator path | Done | Dataset/download tests pass and the full suite reports 116 passed. |
| Cross-15-category execution | Done | `docs/results/all_runs.csv` contains 30 CUDA records covering 15 PatchCore and 15 PaDiM categories. |
| Peak-memory measurement | Accepted limitation | All categories completed on the current 6 GB GPU, but peak memory was not measured. |
