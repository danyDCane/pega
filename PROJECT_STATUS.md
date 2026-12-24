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
| Stage 5D-3 — Review-driven Refinement | 已完成 (`src/benchmark/engine.py`, `src/benchmark/datasets/base.py`, `tests/test_engine.py`)，修正 EvaluationEngine Fallback 例外攔截、將 Dataset Batch Iterator 改為選用介面、處理 Empty Test Generator、統一 Dummy/MVTec 浮點數與整數型態、明確標註 End-to-End Time 語意、加入 Batch Output 驗證，並新增 4 項單元測試，總計 35 項單元測試 100% 全數透過 |

| Repository 初始架構 | 已完成 |
| Dataset Adapter | 已完成（Dummy Dataset Adapter） |
| Model Interface | 已完成 |
| Dummy Model | 已完成 |
| Evaluation Engine | 已完成（EvaluationEngine 支援計時與指標整合） |
| Evaluation Metrics | 已完成（Image/Pixel AUROC & AP） |
| CLI Runner | 尚未實作 |
| Unit Tests | 部分完成（Model、Dataset、Metrics、Engine 測試已通過） |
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
3. 優先確保系統完整性，不為了增加模型數量而犧牲穩定性。
4. 依照實際需求逐步增加套件，不預先安裝不必要的依賴。
5. 使用 AI 工具協助開發、測試、Review 與 Refactoring，並留下紀錄。
6. 所有功能與測試結果都必須經過實際驗證，不得虛報。

## 2.2 開發時程

### 12/23 — 完成 Dummy Pipeline

**最高優先級**

- [x] 定義統一的 Model Interface。
- [x] 實作 Dummy Model。
- [x] 實作 Evaluation Metrics。
- [x] 建立 Dataset Adapter。
- [x] 實作 Evaluation Engine。
- [ ] 支援 CSV / JSON 結果輸出。
- [ ] 建立基本 CLI 操作介面。
- [x] 建立並執行 Unit Tests。
- [ ] 確認 Dummy Pipeline 可以完整執行。

**停損點：** 12/23 結束前，至少確保 Dummy Pipeline 能夠完整跑通。如果時間不足，優先縮小功能範圍，不要急著加入更多模型。

### 12/24 — 整合真實模型

硬體：RTX 5090

- [ ] 確認 GPU 與開發環境相容性。
- [ ] 整合 PatchCore。
- [ ] 驗證 PatchCore 訓練與推論流程。
- [ ] 時間及相容性允許時整合 PaDiM。
- [ ] 確認模型輸出符合統一介面。

PatchCore 優先於 PaDiM。

### 12/25 — 模型實驗與視覺化

- [ ] 使用 MVTec-AD 執行模型實驗。
- [ ] 評估選定的物件類別。
- [ ] 產生模型比較結果。
- [ ] 產生 Comparison Charts。
- [ ] 產生 Anomaly Heatmaps。
- [ ] 檢查實驗結果是否合理。

### 12/26 — Code Review 與文件整理

- [ ] 使用 AI 工具進行 Code Review 與 Refactoring。
- [ ] 將 Review 結果保存至 `docs/ai_reviews/`。
- [ ] 修正重要問題。
- [ ] 完成 README.md。
- [ ] 更新 AI_USAGE_LOG.md。
- [ ] 完成 2～3 頁 Technical Report（PDF）。
- [ ] 完成 15 分鐘面試簡報（PDF）。

### 12/27 — 最終驗收與提交

- [ ] 在乾淨環境測試安裝流程。
- [ ] 完整執行 Benchmark Pipeline。
- [ ] 執行 Unit Tests。
- [ ] 確認結果檔案與視覺化輸出。
- [ ] 檢查 README 與相關文件。
- [ ] 確認 GitHub Repository 內容。
- [ ] 提交作業。

### 12/28 — 面試

- [ ] 進行 15 分鐘專案簡報。
- [ ] 說明系統架構與設計決策。
- [ ] 說明 AI 輔助開發與 Code Review 流程。
- [ ] 說明實驗結果與限制。
- [ ] 準備技術問題與 Q&A。

## 2.3 預期最終交付成果

- 模組化 Benchmark Pipeline。
- 至少兩個可正常運作的模型（視實作與硬體相容性而定）。
- CLI 操作介面。
- CSV / JSON 評估結果。
- 模型比較視覺化圖表。
- Anomaly Heatmaps。
- Unit Tests。
- README.md 與 requirements.txt。
- AI 使用紀錄與 Code Review 紀錄。
- 2～3 頁 Technical Report（PDF）。
- 15 分鐘簡報（PDF）。

---

# 3. 最近完成

## 2026-12-23

- [x] 選定 Assignment 2：Benchmark Pipeline Development。
- [x] 選定 MVTec-AD 作為 Benchmark Dataset。
- [x] 建立 Private GitHub Repository。
- [x] 完成初始 Repository 架構。
- [x] 完成 Cline 與 Gemini API 開發環境設定。
- [x] 確立 Dummy Pipeline 優先的開發策略。
- [x] 確立 PatchCore 與 PaDiM 的後續整合方向。
- [x] 完成第一階段：Model Interface (`BaseModel`) 與 `DummyModel` 實作及對應 Unit Tests (`pytest` 測試全數通過)。
- [x] 完成第二階段：Dataset Interface (`BaseDatasetAdapter`) 與 `DummyDatasetAdapter` 實作及對應 Unit Tests。
- [x] 完成第三階段：Evaluation Metrics (`Image AUROC`, `Image AP`, `Pixel AUROC`, `Pixel AP`) 實作與輸入驗證及對應 Unit Tests。
- [x] 完成第四階段：Evaluation Engine (`EvaluationEngine`) 實作，整合資料載入、模型訓練與推論計時、以及指標評估，並完成對應 Unit Tests。

**目前進度：** Evaluation Engine 已完成並通過測試，Dummy Pipeline 核心元件已全部就緒！準備進行下一階段（CLI Runner 與結果輸出）。

---

# 4. AI Agent 執行規則

所有 Coding Agent 在開始工作前，必須先閱讀：

- `PROJECT_STATUS.md`
- `AGENTS.md`

執行時遵守以下規則：

1. 以本文件記錄的實際實作狀態為準，不得將預期架構視為已完成的功能。
2. 按照規劃代辦的優先順序執行，不要任意跳過重要階段。
3. 每次只處理適當範圍的工作，避免一次修改過多模組。
4. 修改程式碼前，先檢查現有實作，不得未經確認就覆蓋既有內容。
5. 修改完成後，盡可能執行相關測試並確認結果。
6. 不得虛構功能完成狀態、測試結果或 AI Review 紀錄。
7. 完成重要里程碑後，必須更新本文件。
8. 將已完成的工作從規劃代辦移至最近完成，並標記完成日期。
9. 最近完成只記錄重要里程碑；AI 工具使用細節、修改內容與 Review 結果統一記錄在 `docs/AI_USAGE_LOG.md` 及 `docs/ai_reviews/`。
10. 如果實際架構與原先規劃不同，應依照已驗證的實作更新本文件。

**目前最重要的任務：完成 Dummy Pipeline，確認整套 Benchmark 流程可以正常運作，再開始整合 PatchCore 與 PaDiM。**