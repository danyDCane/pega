# MVTec-AD Benchmark Pipeline — 專案狀態

> 最後更新：2026-12-27
> 專案：Pegatron ML Engineer Assignment 2  
> 資料集：MVTec-AD（Voxel51）  
> 作業截止：2026-12-27  
> 面試日期：2026-12-28

---

# 1. 目前架構

## 1.1 專案目標

建立一套以 MVTec-AD 為基礎的 Anomaly Detection Benchmark Pipeline，能夠使用統一的介面，自動評估及比較不同異常檢測模型。

本專案有兩個核心目標：

- **Benchmark System：** 建立可重複使用的評估流程，包含資料載入、模型推論、指標計算及結果輸出。
- **Model Comparison：** 在一致的評估條件下，比較不同模型的異常檢測表現。

最終成果同時支援 CLI 操作與結果視覺化。

## 1.2 預期系統架構

```text
MVTec-AD Benchmark Pipeline
│
├── Dataset Adapter
│   └── MVTec-AD
│
├── Model Interface
│   ├── Dummy Model
│   ├── PatchCore
│   └── PaDiM
│
├── Evaluation Engine
│   ├── Image AUROC
│   ├── Image AP
│   ├── Pixel AUROC
│   ├── Pixel AP
│   └── Inference Latency
│
└── Benchmark Results
    ├── CSV / JSON
    ├── Model Comparison Charts
    └── Anomaly Heatmaps
```

以上為預期架構，實際實作狀態以本文件的進度紀錄為準。

## 1.3 目前 Repository 結構

```text
pega/
├── README.md
├── requirements.txt
├── .gitignore
├── AGENTS.md
├── PROJECT_STATUS.md
├── configs/
│   └── default.yaml
├── data/
│   └── .gitkeep
├── scripts/
│   ├── run_benchmark.py
│   ├── run_transistor_smoke_test.py
│   └── summarize_results.py
├── src/
│   └── benchmark/
│       ├── __init__.py
│       ├── engine.py
│       ├── datasets/
│       ├── models/
│       ├── metrics/
│       └── utils/
├── tests/
│   ├── test_cli.py
│   ├── test_datasets.py
│   ├── test_engine.py
│   ├── test_exporter.py
│   ├── test_metrics.py
│   ├── test_models.py
│   ├── test_mvtec_dataset.py
│   ├── test_patchcore.py
│   └── test_summarizer.py
├── docs/
│   ├── AI_USAGE_LOG.md
│   ├── ai_reviews/
│   └── report/
└── outputs/
    ├── results/
    │   └── .gitkeep
    └── visualizations/
        └── .gitkeep
```

## 1.4 實際實作狀態

| 項目 | 狀態 |
|---|---|
| Stage 10 — Unified Benchmark Pipeline Integration | 已完成 (`scripts/run_benchmark.py`, `src/benchmark/utils/exporter.py`, `tests/test_cli.py`)，執行一次 `scripts/run_benchmark.py` 即可在單次推論完成後自動產出 CSV 紀錄、JSON 記錄、Metrics 統計圖表、Runtime 統計圖表及 Anomaly Heatmaps，支援唯一 `run_id` 貫穿 JSON 與熱圖輸出，新增 `--visualize` 與 `--num-samples` 參數控制；完整 pytest 共 **116 項 100% 全數透過** |
| Stage 9A — README Delivery Refinement | 已完成根目錄 `README.md` 完整化，全面涵蓋 Project Overview、System Architecture、Environment Setup、Dataset Preparation、Execution、Visualization、Results、Testing 與 AI Tools 9 大項目；已同步更新 `docs/AI_USAGE_LOG.md` |
| Stage 8B-3 — Anomaly Localization Visualization | 已完成 (`src/benchmark/utils/anomaly_viz.py`, `scripts/visualize_anomalies.py`, `tests/test_visualize_anomalies.py`)，實作獨立的異常定位四宮格視覺化模組（原始影像、GT Mask、異常熱圖、Overlay），支援正常與異常樣本均衡選取、熱圖與影像尺寸不一致自動重取樣、高解析度 300 DPI PNG 輸出與完整錯誤處理，並新增 6 項單元測試；完整 pytest 共 **92 項 100% 通過**；審查與紀錄存於 `docs/ai_reviews/2026-12-26_stage8b3_anomaly_visualization_review.md` |
| Stage 8B-1R — CLI Review-driven Refinement | 已完成 (`scripts/run_benchmark.py`, `src/benchmark/datasets/{base,mvtec}.py`, `tests/test_cli.py`, `tests/test_mvtec_dataset.py`)，依 Antigravity Review 修正 Dummy CPU Device Metadata、補齊 CLI 數值/範圍/`cuda:N` 裝置驗證、新增 `BaseDatasetAdapter.get_summary()` 公開統計介面、清理未使用 import/死碼/warning，並補強 PatchCore (Mock)、參數傳遞與 JSON/CSV 內容測試；審查與修正紀錄存於 `docs/ai_reviews/2026-12-26_stage8b1_cli_review_and_refinement.md`，完整 pytest **75 項 100% 通過**（PatchCore CLI 真實 GPU 端對端驗證尚未執行） |
| Stage 8B-1 — CLI Benchmark Runner | 已完成 (`scripts/run_benchmark.py`, `tests/test_cli.py`)，使用標準庫 `argparse` 建立統一命令列介面，支援 `--model` (`patchcore` / `dummy`)、`--category`、`--dataset-root`、`--device`、`--batch-size`、`--backbone` 與 `--sampling-ratio` 等參數，完整串接 EvaluationEngine 與 `save_experiment_results()`，並新增 4 項單元測試，總計 **56 項單元測試 100% 全數透過** |
| Stage 7B-2 — Benchmark Result Summary Script | 已完成 (`scripts/summarize_results.py`, `tests/test_summarizer.py`)，實作輕量級 CSV 摘要腳本，支援依 Model 與 Category 篩選、印出易讀的 Console Table，新增 6 項單元測試 |
| Stage 7A-2 / 7A-4 — Unified Experiment Results & Exporter | 已完成 (`src/benchmark/utils/exporter.py`, `tests/test_exporter.py`, `scripts/run_transistor_smoke_test.py`)，建立統一的實驗紀錄格式與 JSON/CSV 匯出模組，並整合進真實 PatchCore 實驗流程 |
| Stage 6A-3 / 6A-4 — PatchCore Environment Setup & Adapter | 已完成 (`src/benchmark/models/patchcore.py`, `tests/test_patchcore.py`)，整合 Anomalib 2.9.1 純 PyTorch PatchcoreModel 與 KCenterGreedy coreset sampling，完成 MVTec-AD transistor 類別真實資料評估 |

| Repository 初始架構 | 已完成 |
| Dataset Adapter | 已完成（MVTec-AD & Dummy） |
| Model Interface | 已完成 |
| Dummy Model | 已完成 |
| PatchCore Model | 已完成 |
| Evaluation Engine | 已完成 |
| Evaluation Metrics | 已完成 |
| CLI Runner | 已完成（`scripts/run_benchmark.py`） |
| Unit Tests | 已完成（共 116 項測試 100% 通過；含 PaDiM、批次執行與下載腳本測試） |
| PaDiM Model | 已完成（`src/benchmark/models/padim.py`、`tests/test_padim.py`，並有 15 類 CUDA 執行紀錄） |
| Batch Benchmark Runner | 已完成（批次子程序、失敗後繼續、跳過有效結果、`--force`、`--summary-only` 與自動彙整） |
| Full Dataset Benchmark | 已完成（`docs/results/all_runs.csv` 與 `model_category_matrix.csv` 共 30 組；PatchCore/PaDiM 各 15 類） |
| Dataset Download Script | 已完成（固定 revision 與結構驗證；從空目錄完整下載仍待實證） |
| Visualization | 已完成（`scripts/visualize_results.py`，已產出 PatchCore transistor Metrics / Runtime 圖表） |

## 1.5 AI 工具分工

| 工具 | 主要用途 |
|---|---|
| Cline + Gemini API | 主要 Coding、Testing、日常 Code Review |
| ChatGPT | 架構討論、任務規劃、Debug 分析、Code Review |
| Codex | 重要程式碼的獨立 Review |
| Antigravity | 備用 Coding Assistance |

所有 AI 工具均須符合本次作業只能使用免費 AI 工具的要求。

---

# 2. 最近完成

## 2026-12-26
- [x] 完成 Stage 9A：README Delivery Refinement，重寫並完整化根目錄 `README.md`，涵蓋 Project Overview、System Architecture、Environment Setup、Dataset Preparation、Execution、Visualization、Results、Testing 與 AI Tools 九大項目。


- [x] 完成 Stage 8B-1：實作統一命令列介面 `scripts/run_benchmark.py`，支援多模型（PatchCore / Dummy）、類別切換、裝置指定、超參數設定與結果自動匯出。
- [x] 新增 `tests/test_cli.py` 驗證參數解析、預設值、自訂參數與 Dummy 整合執行流程。
- [x] 完成 Stage 8B-1R：依 Antigravity Review 修正 Dummy CPU Device Metadata、補齊 CLI 參數與 `cuda:N` 驗證、新增 `BaseDatasetAdapter.get_summary()` / `MVTecDatasetAdapter.get_summary()` 公開統計介面、清理未使用 import/死碼/docstring warning，並補強 `tests/test_cli.py`（Mocked PatchCore、參數傳遞、JSON/CSV 內容、非全零 GT mask 與錯誤處理測試）。
- [x] 保存審查與修正紀錄至 `docs/ai_reviews/2026-12-26_stage8b1_cli_review_and_refinement.md`。
- [x] 執行完整的 `pytest` 測試套件，共 75 項單元測試 100% 全數透過（原 52 項非 CLI 測試無退步；`tests/test_cli.py` 擴充至 23 項；尚待真實 GPU 之 PatchCore CLI 端對端驗證）。
- [x] 完成 Stage 8B-2：實作 `scripts/visualize_results.py`（純 Matplotlib，300 DPI PNG），支援 `--model` / `--category` / `--output-dir` / `--csv`、保留多筆 Run 區別、完整錯誤處理，並新增 `tests/test_visualize_results.py`（11 項測試）。
- [x] 實際執行產出真實數據圖表：`outputs/visualizations/patchcore_transistor_metrics.png` 與 `outputs/visualizations/patchcore_transistor_runtime.png`（PatchCore / transistor 共 2 Runs），並修正 `findfont` 警告。
- [x] 保存本階段審查與修正紀錄至 `docs/ai_reviews/2026-12-26_stage8b2_visualization_review.md`。
- [x] 重新執行完整 `pytest`，共 86 項單元測試 100% 全數透過（2 warnings 皆為第三方 `timm`/`anomalib` FutureWarning）。

## 3. Review Index — Current Resolution (2026-12-27)

The original review findings, verdicts, and dates are historical records and remain unchanged. The statuses below reflect the current checkout.

| Review | Original verdict | Current status | Evidence |
|---|---|---|---|
| Engine memory review (2026-12-24) | PASS WITH CONCERNS | Resolved with accepted limitations | Batch iterators are covered by the 116-test suite; full prediction/embedding accumulation remains documented as a limitation. |
| Stage 5D Code Review (2026-12-25) | PASS WITH CONCERNS | Resolved with accepted limitations | Dtype/global-metric coverage passes; engine memory/fallback limitations remain. |
| PatchCore AUROC Sanity Check (2026-12-26) | PASS | Resolved with accepted limitations | Leakage concern is closed; PatchCore seed is still not fixed. |
| Stage 8B-1 CLI Review (2026-12-26) | PASS WITH ISSUES | Done | `all_runs.csv` contains 30 CUDA runs on RTX 3060 Laptop GPU; CLI E2E is evidenced by those records. |
| Stage 8B-2 Visualization Review (2026-12-26) | PASS WITH ISSUES | Resolved with accepted limitations | Charts pass tests; chart filenames still omit `run_id`. |
| Stage 8B-3 Anomaly Visualization Review (2026-12-26) | PASS WITH ISSUES | Resolved with accepted limitations | Heatmap renderer is tested; standalone regeneration and full-test-set memory remain limitations. |
| Dataset Generalization Audit (2026-12-27) | PASS WITH ISSUES | Resolved with accepted limitations | All 15 categories were executed; peak memory was not measured. |
| Stage 10 Unified Benchmark Pipeline Integration (2026-12-27) | FAIL | Resolved with accepted limitations | Same-run predictions feed heatmaps and JSON has `run_id`; chart run isolation and visualization memory remain limitations. |
| Stage 11 PaDiM Model Integration (2026-12-27) | FAIL | Resolved with accepted limitations | `all_runs.csv` contains 15 PaDiM CUDA runs on RTX 3060 Laptop GPU; PaDiM CLI integration is done, while memory/numerical-test limitations remain. |
| Stage 12 Full Dataset Benchmark Readiness (2026-12-27) | FAIL | Pending | `all_runs.csv` and `model_category_matrix.csv` contain 30 matching runs, but download-from-empty verification remains pending. |
| README Independent Technical Review (2026-12-27) | Requires Significant Revisions | Done | README was updated; the full suite reports 116 passed and documented paths/CLI match current implementation. |

### Current status definitions

- **Done**: Finding was corrected and verified with source, test, or result evidence.
- **Accepted limitation**: The core finding was addressed, but a known limitation remains intentionally documented and is not claimed as fixed.
- **Not applicable**: The recommendation was not adopted, with a documented reason.
- **Pending**: The finding remains unresolved or lacks sufficient verification evidence.

### Current status counts

- Done: 2 reviews
- Resolved with accepted limitations: 8 reviews
- Pending: 1 review
- Not applicable: 0 reviews

### Pending items

- Complete download from an empty directory has not been executed and verified.

## 3. Historical snapshot（已被上方最新狀態取代）

### Latest review: README Independent Technical Review (2026-12-27)

- [x] Completed an independent, read-only technical review of `README.md` against the current source, CLI help, batch runner, exporter, dataset adapter, and tests.
- [x] Verified full-suite status: `python -m pytest -o pythonpath=src -q` fails during collection because `tests/test_batch_benchmark.py:94-95` has an empty `except SystemExit:` block.
- [x] Verified partial status: excluding that broken module gives `96 passed` and 2 dependency `FutureWarning`s.
- [x] Recorded findings covering the dataset manifest contract, incorrect defaults, missing PaDiM/batch documentation, output layout, and stale test count.
- [x] Review report: `docs/ai_reviews/2026-12-27_readme_independent_technical_review.md`
- [ ] Remaining: repair batch test collection, rerun the complete suite, and revise README P0/P1 findings before submission.

此表只保留各次 review 的判定、重點與目前狀態。問題細節、檔案位置、修正方案與驗證結果請查看對應報告的 `Resolution Status`。

| Review | 判定 | 重點 | 狀態 | 報告 |
|---|---|---|---|---|
| Engine memory review | PASS WITH CONCERNS | iterator 已改善，global memory 仍有風險 | Partially addressed | [`2026-12-24_mvtec_engine_memory_review.md`](docs/ai_reviews/2026-12-24_mvtec_engine_memory_review.md) |
| Stage 5D Code Review | PASS WITH CONCERNS | dtype、global metrics、fallback 邊界 | Partially addressed | [`2026-12-25_stage5d_code_review_and_verification.md`](docs/ai_reviews/2026-12-25_stage5d_code_review_and_verification.md) |
| PatchCore AUROC Sanity Check | PASS | 未發現 data leakage 或指標錯誤 | Closed | [`2026-12-26_patchcore_transistor_auroc_sanity_check.md`](docs/ai_reviews/2026-12-26_patchcore_transistor_auroc_sanity_check.md) |
| Stage 8B-1 CLI Review | PASS WITH ISSUES | CLI 驗證已補強，GPU/跨平台/memory 仍待處理 | Partially addressed | [`2026-12-26_stage8b1_cli_review_and_refinement.md`](docs/ai_reviews/2026-12-26_stage8b1_cli_review_and_refinement.md) |
| Stage 8B-2 Visualization Review | PASS WITH ISSUES | Charts 已建立，run-level 隔離未完成 | Pending follow-up | [`2026-12-26_stage8b2_visualization_review.md`](docs/ai_reviews/2026-12-26_stage8b2_visualization_review.md) |
| Stage 8B-3 Anomaly Visualization Review | PASS WITH ISSUES | Heatmap renderer 已建立，整合與 memory 未完成 | Pending follow-up | [`2026-12-26_stage8b3_anomaly_visualization_review.md`](docs/ai_reviews/2026-12-26_stage8b3_anomaly_visualization_review.md) |
| Dataset Generalization Audit | PASS WITH ISSUES | schema/path 正確，大類別與跨類別實驗待驗證 | Pending follow-up | [`2026-12-27_mvtec_generalization_audit_stage2_review.md`](docs/ai_reviews/2026-12-27_mvtec_generalization_audit_stage2_review.md) |
| Stage 10：Unified Benchmark Pipeline Integration | FAIL | run_id 關聯、Charts 隔離、Visualization 記憶體與重複 inference | Pending | [`2026-12-27_benchmark_pipeline_integration_review.md`](docs/ai_reviews/2026-12-27_benchmark_pipeline_integration_review.md) |
| Stage 11：PaDiM Model Integration | FAIL | Git 追蹤、真實 CLI 驗證與 PaDiM memory_bank | Pending | [`2026-12-27_stage11_padim_model_integration_review.md`](docs/ai_reviews/2026-12-27_stage11_padim_model_integration_review.md) |
| Stage 12：Full Dataset Benchmark Readiness | FAIL | Batch Runner、failure/resume、輸出隔離與 30 組完整性 | Pending | [`2026-12-27_stage12_full_dataset_benchmark_readiness_review.md`](docs/ai_reviews/2026-12-27_stage12_full_dataset_benchmark_readiness_review.md) |

### Review status rules

- `Pending` 表示 review 已指出問題，但尚未完成修正與驗證。
- `In Progress` 表示已有修正，仍有測試或實際執行尚未完成。
- `Done` 只有在修正、測試、輸出檢查與必要實際驗證都完成後使用。
