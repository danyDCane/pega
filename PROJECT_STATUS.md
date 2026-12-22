# MVTec-AD Benchmark Pipeline — 專案狀態

> 最後更新：2026-12-23  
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
├── src/
│   └── benchmark/
│       ├── __init__.py
│       └── models/
│           └── __init__.py
├── tests/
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

目前已完成 Repository 初始架構，但尚未開始核心功能實作。

| 項目 | 狀態 |
|---|---|
| Repository 初始架構 | 已完成 |
| Dataset Adapter | 尚未實作 |
| Model Interface | 已完成 |
| Dummy Model | 已完成 |
| Evaluation Engine | 尚未實作 |
| Evaluation Metrics | 尚未實作 |
| CLI Runner | 尚未實作 |
| Unit Tests | 部分完成（Model 測試已通過） |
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

# 2. 規劃代辦

## 2.1 開發原則

1. 先完成 Dummy Pipeline，確保整套 Benchmark 流程可以正常運作。
2. 採用模組化架構，讓未來新增模型時不需要大幅修改既有評估流程。
3. 優先確保