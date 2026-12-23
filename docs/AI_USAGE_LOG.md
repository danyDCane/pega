# AI Usage Log & Project Documentation

## 1. AI Usage Overview
本專案整合了開發進度與 AI 工具使用狀態，致力於高自動化與透明化的作業流程。

### Current Development Status (2026-12-22)

| Item | Current Status |
|---|---|
| Primary Coding Tool | Cline |
| API Provider | Google API |
| Model 1 | Gemini 3.5 Flash Lite |
| Model 2 | Gemini 3.1 Flash Lite |
| Codebase Structure | Initial project skeleton completed |
| Development Stage | Ready to proceed with pipeline implementation |

*Cline is currently the primary development tool. It connects to Google's API and uses Gemini 3.5 Flash Lite and Gemini 3.1 Flash Lite for coding tasks.*

### AI Tools and Usage Summary

| 工具 | 用途 | 狀態 |
|---|---|---|
| Cline | 主要 Coding 與開發 | 主要使用中 |
| ChatGPT | 架構討論與規劃 | 使用中 |
| Gemini | 第二意見 | 規劃使用 |
| VS Code Antigravity | Coding 與 Testing | 曾使用／目前非主力 |
| Codex | Coding 輔助 | 使用中 |
| GitHub Copilot | 程式碼補全 | 規劃使用 |
| Perplexity | 文件搜尋與 Debug | 規劃使用 |
| Gemini API | Pipeline 實驗結果分析 | 規劃使用 |
| Gemini CLI | Coding 與 Testing | 已停用，未使用 |
| Gemini Code Assist | GitHub PR Review | 已停用，未使用 |

---



| 2026-12-23 | Cline + Gemini API | 第三階段 Evaluation Metrics 實作 | 實作 Image/Pixel AUROC 與 AP 指標，並加入完整的輸入驗證（維度、NaN/Inf、非二元標籤、單一類別 AUROC 傳回 NaN 等），同時撰寫對應 Unit Tests (`tests/test_metrics.py`) | 執行 pytest 15 項測試（含 models、datasets、metrics）全數順利通過 |
| 2026-12-23 | Cline + Gemini API | 第四階段 Evaluation Engine 實作 | 實作 EvaluationEngine 類別，整合 Dataset Adapter、Model Interface 與 Evaluation Metrics，並獨立精準計量 training_time 與 inference_time，撰寫對應 Unit Tests (`tests/test_engine.py`) | 執行 pytest 17 項測試（含 models、datasets、metrics、engine）全數順利通過 |


## 2. Detailed AI Usage Log (History)

| 日期 | 工具 | 階段／目的 | Prompt／AI 回答摘要 | 問題與驗證結果 |
|---|---|---|---|---|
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

## 3. Important Events & Reflections

### Event 1：AI 資訊過時與錯誤確認
- **問題：** 依賴過時的 AI 資訊導致誤用已停用的工具 (Gemini CLI/Assist)。
- **改善：** 未來先查詢官方停用公告與更新紀錄，不單純依賴 AI 回答。

### Event 2：跨聊天室資訊共享問題
- **問題：** 資訊分散在不同聊天室，缺乏一致性。
- **改善：** 使用 Project Instructions 管理共同專案知識庫。

### Event 3：自動化資源損耗與編碼問題
- **問題：** 自動化寫入過程中發生中文亂碼，或因覆蓋導致部分歷史紀錄遺失。
- **改善：** 採用標準 UTF-8 編碼確保文字正確，並由 AI 協助進行結構化整併，確保歷史紀錄與最新進度完整保留。

### Event 5：Gemini API 免費額度超限 (Rate Limit Exceeded) (2026-12-23)
- **事件：** 在短時間內進行多次連續的 tool call 與程式碼編寫互動，觸發了 Google AI Studio 免費版 (Free Tier) 的每分鐘輸入 Token 上限 (`generativelanguage.googleapis.com/generate_content_free_tier_input_token_count`, limit: 250,000 tokens/min)。
- **問題：** 導致 API 暫時回傳 Quota exceeded 錯誤，中斷操作。
- **改善措施：**
  1. 每次回覆與工具呼叫時，盡量精簡不必要的冗長上下文輸出，減少每次請求的 Token 消耗量。
  2. 規劃任務時採取「一次一個完整階段」的策略，避免在單一回合中塞入過多查詢與修改。
  3. 若再次遇到 Rate Limit，暫停約 30~60 秒後再繼續。
- **後續驗證方式：** 監控後續互動頻率與每次呼叫的 Token 量，確保不超出每分鐘免費限額。
| 2026-12-23 | Cline + Gemini API | API 額度超限排查 | 遭遇 Gemini API 免費額度超限 (Rate Limit Exceeded) 錯誤，分析原因並記錄至 AI_USAGE_LOG.md | 成功記錄並規劃減量策略 |


---

## 4. AI Improvement Log

| 發現的問題 | 改善措施 | 後續驗證方式 |
|---|---|---|
| AI 提供過時工具資訊 | 交叉驗證官方公告與文件 | 實際測試服務狀態 |
| AI 容易受錯誤前提影響 | 強制 AI 獨立查證資訊來源 | 檢查引用的權威性與時效 |
| 跨對話脈絡缺失 | 統一維護 Project Instructions | 確認資訊同步一致性 |
| 中文編碼與歷史遺失 | 使用 UTF-8 專屬 API 並完整整併文件 | 檢查檔案內容與檢視無亂碼 |