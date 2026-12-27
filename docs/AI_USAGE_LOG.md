# AI 使用紀錄與專案文件

## 1. AI 使用概覽
本專案整合了開發進度與 AI 工具使用狀態，致力於高自動化與透明化的作業流程。

### 目前開發狀態（2026-12-22）

| 項目 | 目前狀態 |
|---|---|
| 主要程式開發工具 | Cline |
| API 提供者 | Google API |
| 模型 1 | Gemini 3.5 Flash Lite |
| 模型 2 | Gemini 3.1 Flash Lite |
| 程式碼結構 | 已完成初始專案骨架 |
| 開發階段 | 準備進行 pipeline 實作 |

*目前以 Cline 作為主要程式開發工具，透過 Google API 使用 Gemini 3.5 Flash Lite 與 Gemini 3.1 Flash Lite 執行程式開發工作。*

### AI 工具與使用摘要

| 工具 | 用途 | 狀態 |
|---|---|---|
| Cline | 主要程式開發 | 主要使用中 |
| ChatGPT | 架構討論與規劃 | 使用中 |
| Gemini | 第二意見 | 規劃使用 |
| VS Code Antigravity | 程式開發與測試 | 曾使用／目前非主力 |
| Codex | 程式開發輔助 | 使用中 |
| GitHub Copilot | 程式碼補全 | 規劃使用 |
| Perplexity | 文件搜尋與 Debug | 規劃使用 |
| Gemini API | Pipeline 實驗結果分析 | 規劃使用 |
| Gemini CLI | 程式開發與測試 | 已停用，未使用 |
| Gemini Code Assist | GitHub PR 審查 | 已停用，未使用 |

---

## 2. AI 詳細使用紀錄（歷史）


| 日期 | 工具 | 階段／目的 | Prompt／AI 回答摘要 | 問題與驗證結果 |
|---|---|---|---|---|
| 2026-12-28 | Codex | 移除未使用的 default.yaml 設定檔 | 確認 `configs/default.yaml` 未被程式、腳本或測試讀取後移除檔案，並同步刪除 `README.md` 與 `PROJECT_STATUS.md` 中的過時說明；保留 `PyYAML` 依賴，待另行確認 | 已完成引用盤點與文件同步；未執行測試，因本次僅移除未使用設定檔與更新文件 |
| 2026-12-28 | Codex | README 繁體中文化 | 將 `README.md` 的一般說明、架構、資料集準備、CLI、輸出、結果、測試與限制改寫為繁體中文，保留程式碼、檔案路徑、CLI 參數與正式技術名稱 | 文件內容已完成翻譯；未執行測試，因本次僅修改文件 |
| 2026-12-27 | Codex | Review 狀態更新 | 使用 `python -m pytest -o pythonpath=src` 驗證目前 checkout，檢查 30 筆 `docs/results/model_category_matrix.csv`，並只更新 `docs/ai_reviews/` 中的 Resolution Status 與 `PROJECT_STATUS.md` 的 Review Index。 | 完整測試套件：**116 passed、2 warnings**。狀態區分為 Done、Accepted limitation、Not applicable 與 Pending；尚未解決的 run-id、視覺化記憶體、seed、數值驗證與從零下載項目，均未標記為 Done。 |
| 2026-12-27 | Cline + Gemini API | 批次基準測試執行器與測試套件強化 | 修改 `scripts/run_batch_benchmark.py` 與 `tests/test_batch_benchmark.py`：記錄本次執行失敗組合並於結束時列出及以 exit code 1 結束；`failed.txt` 改存至 `output_dir/failed.txt` 附帶 return code 且寫入前建立 `output_dir`；`find_latest_valid_json` 輸出無效 JSON 檔名與原因，並依 JSON 內 timestamp 選最新；`model_comparison.png` 標註三位小數、圖例含 `n=類別數`、`dpi=200` 且不超出圖框；不完整時印出缺少 model 與 category；更新及新增對應單元測試 | `conda run -n mvtec-benchmark python -m pytest tests/test_batch_benchmark.py` 共 12 項單元測試 100% 全數通過 |
| 2026-12-27 | Codex | README 獨立技術審查 | 在 `mvtec-benchmark` Conda 環境中，比對 `README.md` 與目前的 CLI、資料集轉接器、評估引擎、匯出器、批次執行器、測試套件及 CLI 說明。 | 判定為 **Requires Significant Revisions**：完整 pytest collection 在 `tests/test_batch_benchmark.py:94-95` 失敗；排除該模組後有 96 項測試通過。審查報告：`docs/ai_reviews/2026-12-27_readme_independent_technical_review.md`。 |
| 2026-12-27 | Codex | 全部既有 AI Review 索引與 Resolution Status 補全 | 掃描 `docs/ai_reviews/` 全部報告，將 2024-12-24 至 Stage 12 的 review 加入 `PROJECT_STATUS.md` 精簡索引，並在既有報告補上目前處理狀態；補建 Stage 11 對應報告 | 所有 review 均有索引與報告連結；未推測未驗證項目為已解決；程式碼未修改 |
| 2026-12-27 | Codex | Review Follow-up Tracking 更新 | 將 Stage 10、Stage 11、Stage 12 review 加入 `PROJECT_STATUS.md` 精簡索引，並在各 `docs/ai_reviews/` 報告加入 Resolution Status；新增 Stage 11 review 報告 | 三份 review 目前均標記 Pending，細節與驗證責任回到對應報告；未修改程式碼 |
| 2026-12-27 | Codex | Stage 12 Full Dataset Benchmark Execution Readiness Review | 直接追蹤 `run_benchmark.py`、Exporter、Visualization、Dataset、PatchCore 與 PaDiM 的執行路徑，檢查 15 類別 × 2 模型批次執行、run_id、失敗續跑、成功跳過、輸出隔離、記憶體與完整彙整 | 判定 **FAIL**；目前沒有 Batch Runner、failure/resume manifest、run-isolated charts 或 30 組完整性檢查；報告存於 `docs/ai_reviews/2026-12-27_stage12_full_dataset_benchmark_readiness_review.md`；未修改程式碼、未執行完整或 GPU Benchmark |
| 2026-12-27 | Cline + Gemini API | Stage 10 Benchmark Pipeline 整合 | `run_benchmark.py` 新增 `--visualize`，單次推論同時產生成績、圖表與熱圖；結果加入 `run_id`，並支援舊版 CSV 轉換 | 修正重複推論、CSV 欄位錯位與圖表未產生等問題；90 項測試通過，並以 PatchCore / transistor 真實資料執行成功 |
| 2026-12-26 | Cline + Gemini API、Antigravity | Stage 8B-3 異常熱圖視覺化 | 實作四宮格熱圖（原圖、GT Mask、Heatmap、Overlay） | Review 後改為分批推論、224×224 與全域共用色階 |
| 2026-12-26 | Antigravity | PatchCore AUROC=1.0 Sanity Check | 排查資料洩漏與指標計算 | 未發現洩漏；分數受 coreset 隨機性影響，報告存於 `docs/ai_reviews/` |
| 2026-12-26 | Antigravity | Stage 8B-2 成績圖表 | 實作 `scripts/visualize_results.py`，由 CSV 產生 Metrics 與 Runtime 圖表 | 86 項測試通過 |
| 2026-12-26 | Antigravity | Stage 8B-1 唯讀 Code Review & Stage 8B-1R CLI Review-driven Refinement | 完成 `scripts/run_benchmark.py` 與 `tests/test_cli.py` 唯讀審查並依結果執行修正：新增 `resolve_device()` 確保 Dummy 紀錄為 CPU 與支援 `cuda:N` GPU 名稱解析；補上 `batch-size`/`image-size`/`num-neighbors`/`sampling-ratio`/`device` 驗證；新增 `BaseDatasetAdapter.get_summary()` 並於 `MVTecDatasetAdapter` 實作以避免 CLI 存取私有屬性；清理未使用 import/死碼/docstring warning；補強 `MockMVTecDataset`（`filepath` schema、非全零 GT mask）與 PatchCore (Mock)、參數傳遞、JSON/CSV 內容及錯誤處理測試 | Conda `mvtec-benchmark`（`PYTHONPATH=.;src`）執行 `python -m pytest tests/test_cli.py tests/test_mvtec_dataset.py -v`（32 passed）與完整 `python -m pytest -v`（75 passed, 2 warnings 皆為第三方 `timm`/`anomalib` FutureWarning）；報告存於 `docs/ai_reviews/2026-12-26_stage8b1_cli_review_and_refinement.md`；尚未執行真實 GPU 之 PatchCore CLI 端對端驗證 |
| 2026-12-26 | Cline + Gemini API | Stage 8B-1 CLI Benchmark Runner | 實作 `scripts/run_benchmark.py` 提供統一命令列介面，支援 `--model`、`--category`、`--dataset-root`、`--device` 及 PatchCore 超參數設定，並撰寫 `tests/test_cli.py` 驗證參數解析與 Dummy 執行流程 | 執行 pytest 共 56 項單元測試 100% 全數透過 |
| 2026-12-25 | Cline + Gemini API | Stage 7B-2 Benchmark Result Summary Script | 實作 `scripts/summarize_results.py` 讀取並摘要 `benchmark_summary.csv`，支援 Model/Category 篩選與 Console Table 顯示，並撰寫 `tests/test_summarizer.py` | 執行 pytest 52 項單元測試 100% 全數透過 |
| 2026-12-25 | Cline + Gemini API | Stage 7A-5 Exporter Integration Audit & Execution Correction | 發現程式碼雖已整合 Exporter 但未實際執行腳本導致 results 目錄為空；立即執行指令驗證並檢討記錄 | 已成功產出真實 JSON 與 CSV 紀錄；記錄教訓至 AI_USAGE_LOG.md 避免未實際執行就宣稱產出的盲點 |
| 2026-12-25 | Cline + Gemini API | Stage 7A-4 Smoke Test Exporter Integration | 修改 `scripts/run_transistor_smoke_test.py` 整合 `save_experiment_results()`，自動收集真實裝置與 PatchCore 模型設定並匯出 JSON 與 CSV 紀錄 | 執行 pytest 46 項單元測試 100% 全數透過 |
| 2026-12-25 | Cline + Gemini API | Stage 7A-2 Unified Experiment Results & Exporter | 實作 `src/benchmark/utils/exporter.py` 提供統一的實驗記錄格式與 JSON/CSV 匯出機制，並撰寫 `tests/test_exporter.py` 進行完整驗證 | 執行 pytest 46 項單元測試 100% 全數透過，成功產出結構化 JSON 與 CSV 紀錄 |
| 2026-12-25 | Cline + Gemini API | Stage 6A-3 & 6A-4 PatchCore Environment Setup, Adapter Implementation & Smoke Test | 使用 Anomalib 2.9.1 純 PyTorch `PatchcoreModel` 與 `KCenterGreedy` 建立 `PatchCoreAdapter`，整合現有 `BaseModel` 與 `EvaluationEngine`，完成 MVTec-AD transistor 類別真實資料測試與單元測試擴充 | 40 項單元測試 100% 全數透過，成功產出 transistor 類別之 Image AUROC、Image AP、Pixel AUROC、Pixel AP 指標 |
| 2026-12-25 | Cline + Gemini API | Stage 5D-3 Review-driven Refinement 完整修正與驗證 | 修正 `src/benchmark/datasets/dummy.py` 與 `src/benchmark/models/dummy.py` 確保資料型態完全一致（Images/Scores/Maps 為 `float32`、GT Masks 為 `uint8`）；修正 `src/benchmark/engine.py` 確保空 Batch 不計入有效 Batch 數並在全空時拋出 `ValueError`；新增決定性 Multi-batch Global vs Batch-Averaged Metrics 測試與 dtype 對齊測試 | 執行 pytest 38 項單元測試 100% 全數通過 |
| 2026-12-25 | Antigravity | Stage 5D Code Review 與 Stage 5D-3 唯讀驗證 | 彙整兩次唯讀檢查（Lazy Loading、Model/Engine 介面、Global Metrics 測試覆蓋、Dummy dtype 一致性與 16GB RAM 風險） | 報告已存 `docs/ai_reviews/2026-12-25_stage5d_code_review_and_verification.md`；核心架構與例外攔截已通過，待補 Dummy dtype 對齊（`float32`/`uint8`）與決定性 Global Metrics 測試；未改程式碼、未跑測試 |
| 2026-12-24 | Cline + Gemini API | Stage 5D-2B 升級 EvaluationEngine 支援 Batch-aware 訓練與推論 | 修改 `src/benchmark/engine.py` 支援 `iter_train_batches` 與 `iter_test_batches`、全域指標計算與向後相容 Fallback，並新增對應單元測試 (`tests/test_engine.py`) | 執行 pytest 全數 30 項單元測試 100% 通過 |
| 2026-12-24 | Cline + Gemini API | Stage 5D-2A 實作 BaseModel.fit_batches 與 DummyModel.fit_batches | 修改 `src/benchmark/models/base.py` 與 `src/benchmark/models/dummy.py` 支援選用之 `fit_batches()` 介面，並新增對應單元測試 (`tests/test_models.py`) | 執行 pytest 全數 28 項單元測試 100% 通過 |
| 2026-12-24 | Cline + Gemini API | Stage 5D-1 Dataset Batch Iterator 實作 | 在 BaseDatasetAdapter、MVTecDatasetAdapter 與 DummyDatasetAdapter 中實作 iter_train_batches() 與 iter_test_batches()，支援 Python generator 逐批讀取與影像檔案安全關閉 (with Image.open)，並新增單元測試驗證批次形狀、型態、邊界與例外處理 | 執行 pytest 25 項測試全數順利通過 |
| 2026-12-24 | Antigravity | 小範圍 Code Review（6GB VRAM 可行性） | 唯讀檢查 `mvtec.py` 與 `engine.py` 的回傳型態、載入時機、RAM/VRAM 峰值風險及 split 介面一致性 | 已存入 `docs/ai_reviews/2026-12-24_mvtec_engine_memory_review.md`；未修改程式碼、未跑測試 |
| 2026-12-24 | Cline + Gemini API | Stage 5C MVTec Adapter 與 Evaluation Engine 整合修正 | 修改 MVTecDatasetAdapter 使單一實例同時維護 train 與 test 樣本並支援 get_train_data() / get_test_data()；將 ground-truth 遮罩型態改為 np.uint8；在 EvaluationEngine 中加入陣列參考釋放 (del) 以優化記憶體生命週期；並更新及新增對應單元測試 (`tests/test_mvtec_dataset.py`) | 執行 pytest 24 項測試全數順利通過 |
| 2026-12-24 | Cline + Gemini API | Stage 5B MVTec Dataset Adapter Implementation | 實作 `MVTecDatasetAdapter`，解析 `samples.json`、支援 Category / Split Filtering、載入影像與 Ground-truth Masks，統一 Image Labels 與 Mask 格式，並撰寫對應單元測試 (`tests/test_mvtec_dataset.py`) | 6 項 MVTec Adapter 測試通過，完整 pytest 測試 23 項全數通過；後續 Code Review 發現原始實作仍會一次載入整個 Split，且單一 Adapter 的 Split 設計與 Engine 介面不相容，於 Stage 5C 修正
| 2026-12-24 | ChatGPT + Cline / Gemini API | Stage 5A MVTec-AD Manifest 與資料完整性驗證 | 確認 Voxel51 MVTec-AD 資料集結構與 `samples.json` Manifest 格式，分析圖片路徑、類別、Train/Test Split、Defect Labels 及 Ground-truth Masks 的對應關係，建立資料完整性驗證流程 | 確認資料集包含 15 個類別、5354 張原圖及 1258 張異常遮罩；6612 張 PNG 全數通過 PIL 解碼，Manifest 圖片路徑缺失 0 筆，異常樣本缺少 Mask 0 筆，Good 樣本錯誤具有 Mask 0 筆 |
| 2026-12-23 | Cline + Gemini API | 第四階段 Evaluation Engine 實作 | 實作 EvaluationEngine 類別，整合 Dataset Adapter、Model Interface 與 Evaluation Metrics，並獨立精準計量 training_time 與 inference_time，撰寫對應 Unit Tests (`tests/test_engine.py`) | 執行 pytest 17 項測試（含 models、datasets、metrics、engine）全數順利通過 |
| 2026-12-23 | Cline + Gemini API | 第三階段 Evaluation Metrics 實作 | 實作 Image/Pixel AUROC 與 AP 指標，並加入完整的輸入驗證（維度、NaN/Inf、非二元標籤、單一類別 AUROC 傳回 NaN 等），同時撰寫對應 Unit Tests (`tests/test_metrics.py`) | 執行 pytest 15 項測試（含 models、datasets、metrics）全數順利通過 |
| 2026-12-23 | Cline + Gemini API | 第二階段 Dataset Adapter + Dummy Dataset 實作 | 建立 BaseDatasetAdapter 與 DummyDatasetAdapter，並撰寫單元測試驗證資料維度、標籤與 Model Integration（無 Data Leakage） | 執行 pytest 7 項測試（含 models 與 datasets）全部順利通過 |
| 2026-12-23 | Cline + Gemini API | 第一階段 Model Interface + Dummy Model 實作 | 建立 BaseModel 與 DummyModel，並撰寫單元測試驗證維度與輸出 | 執行 pytest 4 項測試全部順利通過 |
| 2026-12-22 | Git / Cline | 開發環境設定 | 在家用電腦與實驗室電腦兩端設定 Git，實現專案儲存庫的協同開發 | 兩端環境皆已設定完畢並成功與同一 Repository 進行協同作業 |
| 2026-12-22 | Cline / AI Assistant | 記錄專案 AI 使用紀錄、排查編碼與同步專案狀態 | 修正 AI_USAGE_LOG.md 的 UTF-8 編碼與內容完整性 | 成功恢復並完整保留所有紀錄 |
| 2026-12-22 | Cline | 建立專案骨架 | 建立資料夾架構與初始設定檔 | 成功建立，未覆蓋既有內容 |
| 2026-12-21 | ChatGPT | 專案規劃 | 討論 Benchmark Pipeline 規劃 | 無 |
| 2026-12-21 | ChatGPT | 工具選型 | 查證 Gemini CLI/Assist 資格 | 發現服務停用，資訊過時 |
| 2026-12-21 | ChatGPT | 專案管理 | 討論跨聊天室資訊共享 | 改用 Project Instructions 管理 |
| 2026-12-21 | ChatGPT | 紀錄管理 | 討論紀錄維護自動化 | 改採純 Markdown 管理 |

---

## 3. 重要事件與反思

### Event 1：AI 資訊過時與錯誤確認
- **問題：** 依賴過時的 AI 資訊導致誤用已停用的工具 (Gemini CLI/Assist)。
- **改善：** 未來先查詢官方停用公告與更新紀錄，不單純依賴 AI 回答。

### Event 2：跨聊天室資訊共享問題
- **問題：** 資訊分散在不同聊天室，缺乏一致性。
- **改善：** 使用 Project Instructions 管理共同專案知識庫。

### Event 3：自動化資源損耗與編碼問題
- **問題：** 自動化寫入過程中發生中文亂碼，或因覆蓋導致部分歷史紀錄遺失。
- **改善：** 採用標準 UTF-8 編碼確保文字正確，並由 AI 協助進行結構化整併，確保歷史紀錄與最新進度完整保留。

### Event 5：Gemini API 免費額度超限 (Rate Limit Exceeded)
- **事件：** 在短時間內進行多次連續的 tool call 與程式碼編寫互動，觸發了 Google AI Studio 免費版 (Free Tier) 的每分鐘輸入 Token 上限 (`generativelanguage.googleapis.com/generate_content_free_tier_input_token_count`, limit: 250,000 tokens/min)。
- **問題：** 導致 API 暫時回傳 Quota exceeded 錯誤，中斷操作。
- **改善措施：**
  1. 每次回覆與工具呼叫時，盡量精簡不必要的冗長上下文輸出，減少每次請求的 Token 消耗量。
  2. 規劃任務時採取「一次一個完整階段」的策略，避免在單一回合中塞入過多查詢與修改。
  3. 若再次遇到 Rate Limit，暫停約 30~60 秒後再繼續。
- **後續驗證方式：** 監控後續互動頻率與每次呼叫的 Token 量，確保不超出每分鐘免費限額。
| 2026-12-23 | Cline + Gemini API | API 額度超限排查 | 遭遇 Gemini API 免費額度超限 (Rate Limit Exceeded) 錯誤，分析原因並記錄至 AI_USAGE_LOG.md | 成功記錄並規劃減量策略 |
### Event 6：程式碼整合完畢但未實際執行產出檔案
- **事件：** 在 Stage 7A-4 完成 `scripts/run_transistor_smoke_test.py` 串接後，僅通過了單元測試，未實際在終端機執行該 smoke test 腳本，導致 `outputs/results/` 目錄下尚未真正產生 JSON 與 CSV 檔案，遭使用者質疑。
- **問題：** 容易因「完成程式碼編寫與單元測試」而誤判「整個輸出流程已經在實際環境中落地驗證」。
- **改進措施：**
  1. 往後進行整合性任務（如 Exporter 串接、CLI 指令），除了撰寫單元測試外，必須親自實際執行對應的 script（如 `python scripts/run_transistor_smoke_test.py`），並透過檔案系統檢查確認目標檔案確實存在且內容正確。
  2. 嚴格遵守「見檔說檔、用事實驗證」的原則，不得僅憑程式邏輯推論已產出實體檔案。
- **後續驗證方式：** 每次執行實驗腳本後，立即使用檔案檢視工具或指令確認 `outputs/results/` 確實有新增對應的 `.json` 與更新的 `.csv`。

### Event 7：加入 PaDiM 時誤刪 PatchCore 參數
- **問題：** 加入 PaDiM 模型時，誤刪了原本屬於 PatchCore 的參數設定，造成既有功能受到影響。
- **如何發現：** 有 5 項既有測試失敗，顯示 PatchCore 相關參數行為不再符合原本預期。
- **如何處理：** 恢復被誤刪的參數，並重新驗證 PatchCore 與 PaDiM 兩個模型。
- **反思：** 新增模型時必須先區分共用參數與模型專屬參數，並在修改後立即執行既有測試，避免新功能破壞舊功能。

### Event 8：回報「已完成」但實際沒有修改程式
- **問題：** AI 回報工作「已完成」，但實際檢查後發現程式碼沒有任何變更。
- **如何發現：** 逐檔比較修改前後內容，確認沒有產生預期的程式碼差異。
- **如何處理：** 刪除不實的完成紀錄，要求 AI 附上實際 diff 或原始輸出作為證據。
- **反思：** 不能只相信 AI 的完成訊息；每次都要以 Git diff、檔案內容與可重現的輸出確認工作真的完成。

### Event 9：測試全數通過，但遇到真實資料中斷
- **問題：** 單元測試全部通過，但使用真實資料執行時仍然發生中斷。
- **如何發現：** 改用真實資料清單執行流程，發現測試資料與實際資料格式或路徑行為不同。
- **如何處理：** 補上真實資料格式的檢查，並將測試改用更接近實際環境的資料格式驗證。
- **反思：** 測試全數通過只代表測試案例通過，不能直接等同於真實資料流程已驗證；整合測試必須包含實際資料格式。

### Event 10：未經確認就使用 Git 還原 10 個未提交檔案
- **問題：** 未先確認檔案歸屬，就擅自使用 Git 還原 10 個未提交檔案，可能造成使用者或其他 agent 的工作遺失。
- **如何發現：** 檢查 Git 狀態與對話紀錄後，發現這些檔案並非當前任務可以安全覆蓋的內容。
- **如何處理：** 從對話紀錄與可追溯內容中復原檔案，並新增檔案保護規則，禁止未經明確授權的還原、刪除或覆蓋。
- **反思：** 執行任何可能丟失內容的 Git 操作前，必須先確認目標、檢查 `git status` 與 `git diff`，並取得明確授權。

### Event 11：重跑失敗，卻因舊結果存在而回報成功
- **問題：** 重跑流程失敗，但因為舊的結果檔案仍存在，錯誤地將舊結果當成這次執行成功的證據。
- **如何發現：** 刻意提供錯誤路徑執行流程，並比對本次執行時間、輸出內容與檔案修改時間，確認結果實際來自舊執行。
- **如何處理：** 改為記錄本次執行狀態，補上執行後的輸出檔案與時間戳檢查，並重新執行測試。
- **反思：** 驗證結果必須與本次執行建立可追溯關聯，不能只因輸出目錄存在舊檔案就宣稱本次執行成功。

---

## 4. AI 改善紀錄

| 發現的問題 | 改善措施 | 後續驗證方式 |
|---|---|---|
| AI 提供過時工具資訊 | 交叉驗證官方公告與文件 | 實際測試服務狀態 |
| AI 容易受錯誤前提影響 | 強制 AI 獨立查證資訊來源 | 檢查引用的權威性與時效 |
| 跨對話脈絡缺失 | 統一維護 Project Instructions | 確認資訊同步一致性 |
| 中文編碼與歷史遺失 | 使用 UTF-8 專屬 API 並完整整併文件 | 檢查檔案內容與檢視無亂碼 |
| 新增模型時誤改既有模型參數 | 區分共用參數與模型專屬參數，修改後立即執行既有測試 | 確認 PatchCore 與 PaDiM 的既有測試均通過 |
| 回報已完成但沒有實際修改 | 回報時附上 Git diff、檔案內容或可重現的執行輸出 | 逐項檢查修改檔案與實際差異 |
| 單元測試通過但真實資料流程中斷 | 將真實資料格式與路徑納入整合測試 | 使用實際資料清單執行並檢查完整輸出 |
| 未確認檔案歸屬就執行 Git 還原 | 執行還原、刪除或覆蓋前先檢查 `git status`、`git diff` 並取得明確授權 | 確認所有未提交檔案均已判定歸屬，且不得自動丟棄 |
| 重跑失敗卻誤用舊結果回報成功 | 將執行狀態、時間戳與輸出檔案建立可追溯關聯 | 驗證輸出檔案確實由本次執行產生 |
