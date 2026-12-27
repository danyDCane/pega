# MVTec-AD Benchmark Pipeline

這是一套以 PyTorch 建立、模組化且可重複使用的 MVTec-AD 非監督式工業異常檢測基準測試流程。主要基準測試比較 **PatchCore** 與 **PaDiM** 在全部 15 個 MVTec-AD 類別上的表現。**DummyModel** 僅用於流程檢查與隨機基準，不包含在完整 15 類別 benchmark 結果中。

## 1. 測試目標

本專案在 15 個 MVTec-AD 類別上比較 **PatchCore** 與 **PaDiM**，評估範圍包含：

- **影像層級異常檢測**：AUROC 與 Average Precision。
- **像素層級異常定位**：AUROC 與 Average Precision。
- **執行效率**：訓練時間與推論延遲。

DummyModel 是用來檢查 pipeline 流程的隨機基準，不視為完整 15 類別 benchmark 結果。

## 2. 快速開始

請先確認已安裝 Anaconda 或 Miniconda：

```bash
git clone https://github.com/danyDCane/pega.git
cd pega
conda create -n mvtec-benchmark python=3.11 -y
conda activate mvtec-benchmark
pip install "torch>=2.10" torchvision --index-url https://download.pytorch.org/whl/cu126
pip install -r requirements.txt
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
python scripts/download_dataset.py
python scripts/run_batch_benchmark.py --dataset-root data/mvtec-ad
```

在 Windows 上省略 `--index-url` 時會安裝 CPU 版本。`cu126` 適合作者使用的 RTX 3060；其他顯示卡與驅動程式請依硬體環境，從 PyTorch 官方網站選擇相容的 `torch>=2.10` 版本。

第一次使用時，程式會自動下載預訓練 backbone 權重。`python -c` 指令用來確認 Torch 版本與 CUDA 是否可用。

## 3. 系統架構

```text
download_dataset.py (scripts/download_dataset.py)
        |
        v
run_batch_benchmark.py (scripts/run_batch_benchmark.py)
        |
        v
run_benchmark.py (scripts/run_benchmark.py；每個模型／類別使用獨立 subprocess)
        |
        v
資料集轉接器 (src/benchmark/datasets/)
        +--> 模型轉接器 (src/benchmark/models/)
                       |
                       v
              EvaluationEngine (src/benchmark/engine.py)
                       |
                       v
              匯出器 (src/benchmark/utils/exporter.py)
                       +--> 熱圖與圖表 (src/benchmark/utils/、scripts/)
                       +--> 摘要彙整 (scripts/run_batch_benchmark.py)
```

資料集轉接器會驗證 Voxel51 manifest，並以批次方式載入資料。模型轉接器包含 `PatchCoreAdapter`、`PaDiMAdapter` 與 `DummyModel`。評估引擎負責計算影像／像素指標與執行時間；匯出器會寫出 JSON / CSV 紀錄，視覺化工具則產生異常熱圖與圖表。

## 4. 資料集準備

本 pipeline 僅支援由 `samples.json` manifest 管理的 **Voxel51 MVTec-AD** 格式。不支援沒有 manifest 的一般資料夾階層格式。

每筆樣本必須包含 `filepath`、`split`、`category.label` 與 `defect.label`。如果測試樣本的 `defect.label` 不是 `good`，還必須包含 `defect_mask.mask_path`。

正常訓練樣本範例：

```json
{
  "filepath": "data/data_0/176.png",
  "split": "train",
  "category": {"label": "transistor"},
  "defect": {"label": "good"}
}
```

異常測試樣本的遮罩路徑範例：

```json
{
  "filepath": "data/data_0/002.png",
  "split": "test",
  "category": {"label": "transistor"},
  "defect": {"label": "bent_lead"},
  "defect_mask": {
    "mask_path": "fields/defect_mask/defect_mask_0/002_mask.png"
  }
}
```

MVTec-AD 採用 **CC BY-NC-SA 4.0** 授權，僅供非商業研究使用。

## 5. 批次基準測試執行器

使用以下指令，以 PatchCore 與 PaDiM 評估全部 15 個類別：

```bash
python scripts/run_batch_benchmark.py --dataset-root data/mvtec-ad
```

### CLI 參數與功能

- `--models`：要評估的模型；預設為 `patchcore padim`。
- `--categories`：要評估的類別；預設為全部 15 個 MVTec-AD 類別。
- `--dataset-root`：傳給每個單次執行 subprocess 的資料集根目錄。
- `--device`：目標執行裝置（`cpu`、`cuda` 或 `cuda:N`）。
- `--output-dir`：每次執行的結果目錄；預設為 `outputs/full/results`。
- `--viz-output-dir`：批次視覺化目錄；預設為 `outputs/full/visualizations`。
- `--summary-dir`：彙整摘要目錄；預設為 `outputs/full/summary`。
- `--force`：重新執行已存在且有效的實驗。
- `--summary-only`：略過執行，只彙整既有結果。

已完成且有效的執行會自動略過。失敗的 subprocess 會記錄在 `--output-dir/failed.txt`（預設為 `outputs/full/results/failed.txt`）；當指定的組合尚未全部完成時，批次指令會回傳非零狀態碼。重新執行相同指令即可繼續缺少的組合。

## 6. 單次執行 CLI

單次執行入口是 `scripts/run_benchmark.py`。以下內容與其 `parse_args()` 預設值一致：

| 參數 | 預設值 | 說明 |
|---|---|---|
| `--model` | `patchcore` | 可選：`patchcore`、`padim`、`dummy`。 |
| `--category` | `transistor` | MVTec-AD 類別名稱。 |
| `--dataset-root` | `D:\datasets\mvtec-ad` | 作者的本機預設路徑；其他環境必須指定自己的資料集路徑。 |
| `--device` | 若可用則為 `cuda`，否則為 `cpu` | 支援 `cpu`、`cuda` 與 `cuda:N`。 |
| `--batch-size` | `32` | 訓練與推論的 batch size。 |
| `--image-size H W` | `224 224` | 輸入影像的高度與寬度。 |
| `--backbone` | `resnet18` | backbone 名稱。 |
| `--sampling-ratio` | `0.1` | 僅供 PatchCore 使用的 coreset sampling ratio。 |
| `--num-neighbors` | `9` | 僅供 PatchCore 使用的最近鄰數量。 |
| `--seed` | `42` | 僅供 PaDiM 使用的特徵選擇 seed。 |
| `--output-dir` | `outputs/results` | 單次執行的 JSON 與 CSV 目錄。 |
| `--visualize` | 停用 | 同時產生熱圖與摘要圖表。 |
| `--num-samples` | `8` | 啟用視覺化時要產生熱圖的樣本數。 |
| `--viz-output-dir` | `outputs/visualizations` | 視覺化輸出目錄。 |

範例：

```bash
python scripts/run_benchmark.py --model dummy --category transistor --device cpu --dataset-root data/mvtec-ad
python scripts/run_benchmark.py --model patchcore --category transistor --device cuda:0 --dataset-root D:\datasets\mvtec-ad --backbone resnet18 --sampling-ratio 0.1 --num-neighbors 9
python scripts/run_benchmark.py --model padim --category transistor --device cuda:0 --dataset-root D:\datasets\mvtec-ad --backbone resnet18 --seed 42
```

`--seed` 只影響 PaDiM；`--sampling-ratio` 與 `--num-neighbors` 只影響 PatchCore。

## 7. 輸出內容

單次執行的輸出結構：

```text
outputs/results/
├── <Model>_<category>_<run-id>_<timestamp>.json
└── benchmark_summary.csv

outputs/visualizations/
├── <model>_<category>_metrics.png
├── <model>_<category>_runtime.png
└── <category>/<run_id 前 8 個字元>/
    └── *_sample_*.png                 # 四宮格異常熱圖
```

Metrics 與 runtime 圖表位於 `outputs/visualizations/` 根目錄；只有異常熱圖會放在 `<category>/<run_id 前 8 個字元>/` 下。

批次輸出會在 `outputs/full/` 下使用相同的結構：

```text
outputs/full/
├── results/
│   ├── <Model>_<category>_<run-id>_<timestamp>.json
│   ├── benchmark_summary.csv
│   └── failed.txt                     # 僅在執行失敗時建立
├── visualizations/
│   ├── <model>_<category>_metrics.png
│   ├── <model>_<category>_runtime.png
│   └── <category>/<run_id 前 8 個字元>/*_sample_*.png
└── summary/
    ├── model_category_matrix.csv
    ├── model_summary.csv
    ├── model_comparison.png
    └── missing_experiments.json
```

JSON 檔案包含執行 metadata、模型／裝置設定、指標與時間資訊。CSV 檔案提供單次紀錄與彙整資料。圖表用於比較指標或執行時間；熱圖則顯示輸入影像、真實遮罩、預測異常圖與疊合結果。

## 8. 結果

已記錄的 15 類別摘要位於 [`docs/results/model_summary.csv`](docs/results/model_summary.csv)，完整的類別明細位於 [`docs/results/model_category_matrix.csv`](docs/results/model_category_matrix.csv)。

![模型比較](docs/results/model_comparison.png)

| 模型 | 類別數 | Image AUROC | Image AP | Pixel AUROC | Pixel AP | 訓練時間（秒） | 推論時間（秒） |
|---|---:|---:|---:|---:|---:|---:|---:|
| PatchCore | 15 | 0.971 | 0.990 | 0.974 | 0.511 | 812.45 | 73.42 |
| PaDiM | 15 | 0.897 | 0.946 | 0.960 | 0.398 | 100.02 | 46.62 |

以上結果使用 ResNet-18、224×224 輸入，並在 RTX 3060 Laptop GPU 上執行。PatchCore 使用 `layer2` / `layer3`；PaDiM 使用 `layer1` / `layer2` / `layer3`。每個模型／類別組合執行一次，時間僅供參考。

隨機基準的 Image AUROC 與 Pixel AUROC 為 0.5。依此資料集的正負樣本比例，Image AP 約為 0.72；當像素分數為隨機時，Pixel AP 等於各類別的異常像素比例。

## 9. 新增模型

若要新增模型：

1. 在 `src/benchmark/models/` 下實作符合 `BaseModel` 的轉接器（`fit`、選用的 `fit_batches` 與 `predict`）。
2. 在 `scripts/run_benchmark.py` 加入模型選項、建構分支、設定 metadata 與顯示名稱。
3. 在 `scripts/run_batch_benchmark.py` 的 `MODELS` 加入模型 key 與顯示名稱。
4. 新增 fitting、prediction shape、CLI 設定、匯出欄位與批次選擇的測試。

## 10. 測試

執行完整測試套件：

```bash
python -m pytest -o pythonpath=src
```

截至 2026-12-27，完整測試套件共收集並通過 **116 項測試**，另有 **2 個 dependency FutureWarning**：

```text
====================== 116 passed, 2 warnings in 28.43s =======================
```

## 11. AI 使用紀錄

本專案在開發、審查與驗證過程中使用了 AI 工具。Cline / Gemini 協助程式開發與測試；ChatGPT 協助架構與規劃；Codex 執行實作審查與驗證；Antigravity 協助程式碼審查與驗證。詳細紀錄請參考 [`docs/AI_USAGE_LOG.md`](docs/AI_USAGE_LOG.md)，審查報告位於 [`docs/ai_reviews/`](docs/ai_reviews/)。

## 12. 已知限制

- PatchCore 目前尚未固定 random seed。
- 目前無法從保存的執行結果獨立重新產生熱圖；必須在 benchmark 執行時使用 `--visualize`。
