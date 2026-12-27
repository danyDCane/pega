# Stage 8B-3: Anomaly Localization Visualization Review Report
> Date: 2026-12-26  
> Task: Implement Stage 8B-3 Anomaly Localization Visualization for MVTec-AD PatchCore Benchmark Pipeline.

---

## 1. Summary of Changes

1. **Core Visualization Module (`src/benchmark/utils/anomaly_viz.py`)**:
   - Implemented `select_visualization_samples(...)` to provide balanced sampling across normal (label=0) and anomaly (label=1) test cases.
   - Implemented `render_four_panel_visualization(...)` producing 2x2 four-panel figures:
     1. **Original Image**
     2. **Ground Truth Mask**
     3. **Anomaly Heatmap**
     4. **Overlay** (Anomaly heatmap overlaid onto original image with transparency)
   - Robust error handling for empty datasets, missing anomaly maps, or missing ground truth masks.
   - Automated spatial resizing using PIL `BILINEAR` for heatmaps and `NEAREST` for masks when spatial resolutions differ from the original image.
   - High-resolution 300 DPI rendering annotated with category, sample ID, actual label, and prediction score.

2. **CLI Script (`scripts/visualize_anomalies.py`)**:
   - Standalone CLI entrypoint supporting `--model`, `--category`, `--num-samples`, `--output-dir`, and model hyperparameters (`--backbone`, `--sampling-ratio`, `--device`).
   - Reuses existing `MVTecDatasetAdapter`, `PatchCoreAdapter` / `DummyModel`, and `EvaluationEngine` inference outputs without violating isolation rules or re-running training/benchmarking logic.

3. **Unit Testing (`tests/test_visualize_anomalies.py`)**:
   - Added 6 comprehensive unit tests covering:
     - Balanced normal & anomaly sample selection.
     - Empty dataset error handling.
     - Successful 4-panel rendering with dummy/mock data.
     - Mismatched image, heatmap, and mask dimensions.
     - Missing anomaly map and missing GT mask exception handling.

---

## 2. Test Results

- All 92 unit tests passed successfully (100% success rate):
  ```bash
  92 passed, 2 warnings in 27.43s
  ```

---

## 3. Limitations & Future Work

- Visualization generation relies on model inference on test samples; running PatchCore on real GPU datasets requires a CUDA-enabled environment.

## Resolution Status

| Finding | Status | Current result |
|---|---|---|
| 四宮格 Heatmap renderer 與基本測試 | Addressed | 模組與測試已加入工作樹 |
| Standalone inference、完整測試集 RAM 與 run_id 整合 | Pending | Stage 10/12 仍確認這些整合問題 |
## Resolution Status — Current (2026-12-27)

| Finding | Status | Evidence |
|---|---|---|
| Heatmap renderer correctness | Done | Heatmap tests and the full 116-test suite pass. |
| Standalone regeneration and full-test-set memory | Accepted limitation | Heatmaps require a benchmark run with --visualize; engine visualization retains complete prediction arrays. |
