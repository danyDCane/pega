# MVTec-AD Benchmark Pipeline — 專案狀態

> 最後更新：2026-12-26  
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
| Unit Tests | 已完成（共 75 項測試 100% 通過） |
| Visualization | 尚未實作 |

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

- [x] 完成 Stage 8B-1：實作統一命令列介面 `scripts/run_benchmark.py`，支援多模型（PatchCore / Dummy）、類別切換、裝置指定、超參數設定與結果自動匯出。
- [x] 新增 `tests/test_cli.py` 驗證參數解析、預設值、自訂參數與 Dummy 整合執行流程。
- [x] 完成 Stage 8B-1R：依 Antigravity Review 修正 Dummy CPU Device Metadata、補齊 CLI 參數與 `cuda:N` 驗證、新增 `BaseDatasetAdapter.get_summary()` / `MVTecDatasetAdapter.get_summary()` 公開統計介面、清理未使用 import/死碼/docstring warning，並補強 `tests/test_cli.py`（Mocked PatchCore、參數傳遞、JSON/CSV 內容、非全零 GT mask 與錯誤處理測試）。
- [x] 保存審查與修正紀錄至 `docs/ai_reviews/2026-12-26_stage8b1_cli_review_and_refinement.md`。
- [x] 執行完整的 `pytest` 測試套件，共 75 項單元測試 100% 全數透過（原 52 項非 CLI 測試無退步；`tests/test_cli.py` 擴充至 23 項；尚待真實 GPU 之 PatchCore CLI 端對端驗證）。
