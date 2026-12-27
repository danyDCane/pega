# MVTec-AD Benchmark Pipeline

A robust, modular PyTorch benchmark pipeline for unsupervised industrial anomaly detection on the MVTec-AD dataset. The primary benchmark compares **PatchCore** and **PaDiM** across all 15 MVTec-AD categories. **DummyModel** is used only for pipeline checks and a random baseline; it was not run across the complete 15-category benchmark.

## 1. Testing Objective

The primary benchmark compares **PatchCore** and **PaDiM** across the 15 MVTec-AD categories. Evaluation covers:

- **Image-level anomaly detection**: AUROC and Average Precision.
- **Pixel-level anomaly localization**: AUROC and Average Precision.
- **Execution efficiency**: training time and inference latency.

DummyModel is a random baseline for checking the pipeline flow and is not included as a completed 15-category benchmark result.

## 2. Quick Start

Ensure that Anaconda or Miniconda is installed:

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

On Windows, omitting `--index-url` installs the CPU build. `cu126` is suitable for the author's RTX 3060; other graphics cards and drivers should use the compatible `torch>=2.10` build selected from the official PyTorch website.

Pretrained backbone weights are downloaded automatically on first use. The python -c command checks the installed Torch version and CUDA availability.

## 3. System Architecture

```text
download_dataset.py (scripts/download_dataset.py)
        |
        v
run_batch_benchmark.py (scripts/run_batch_benchmark.py)
        |
        v
run_benchmark.py (scripts/run_benchmark.py; one independent subprocess per model/category)
        |
        v
Dataset Adapter (src/benchmark/datasets/)
        +--> Model Adapters (src/benchmark/models/)
                       |
                       v
              EvaluationEngine (src/benchmark/engine.py)
                       |
                       v
              Exporter (src/benchmark/utils/exporter.py)
                       +--> Heatmaps and charts (src/benchmark/utils/, scripts/)
                       +--> Summary aggregation (scripts/run_batch_benchmark.py)
```

The dataset adapter verifies the Voxel51 manifest and loads data in batches. Model adapters include `PatchCoreAdapter`, `PaDiMAdapter`, and `DummyModel`. The evaluation engine computes image/pixel metrics and timing, while the exporter writes JSON/CSV records and the visualization utilities write heatmaps and charts.

## 4. Dataset Preparation

The pipeline exclusively supports the **Voxel51 MVTec-AD** format governed by a `samples.json` manifest. Standard folder hierarchies without a manifest are not supported by the adapter.

Each sample must contain `filepath`, `split`, `category.label`, and `defect.label`. A test sample whose `defect.label` is not `good` must also contain `defect_mask.mask_path`.

Example normal training sample:

```json
{
  "filepath": "data/data_0/176.png",
  "split": "train",
  "category": {"label": "transistor"},
  "defect": {"label": "good"}
}
```

An anomalous test sample uses a mask path such as:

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

MVTec-AD is licensed under **CC BY-NC-SA 4.0** and is intended for non-commercial research use.

## 5. Batch Benchmark Runner

To evaluate all 15 categories with PatchCore and PaDiM:

```bash
python scripts/run_batch_benchmark.py --dataset-root data/mvtec-ad
```

### CLI Arguments and Features

- `--models`: Models to evaluate; default is `patchcore padim`.
- `--categories`: Categories to evaluate; default is all 15 MVTec-AD categories.
- `--dataset-root`: Dataset root passed to each single-run subprocess.
- `--device`: Target execution device (`cpu`, `cuda`, or `cuda:N`).
- `--output-dir`: Per-run results directory; default `outputs/full/results`.
- `--viz-output-dir`: Batch visualization directory; default `outputs/full/visualizations`.
- `--summary-dir`: Aggregated summary directory; default `outputs/full/summary`.
- `--force`: Re-run existing valid experiments.
- `--summary-only`: Skip execution and aggregate existing results.

Already completed valid runs are skipped automatically. Failed subprocesses are recorded in `--output-dir/failed.txt` (default `outputs/full/results/failed.txt`) and the batch command returns a non-zero status when requested combinations are incomplete. Re-running the same command resumes the missing combinations.

## 6. Single-run CLI

The single-run entry point is `scripts/run_benchmark.py`. These values mirror its `parse_args()` defaults:

| Argument | Default | Description |
|---|---|---|
| `--model` | `patchcore` | Choices: `patchcore`, `padim`, `dummy`. |
| `--category` | `transistor` | MVTec-AD category name. |
| `--dataset-root` | `D:\datasets\mvtec-ad` | Author's local default; other computers must specify their own dataset path. |
| `--device` | `cuda` if available, otherwise `cpu` | Supports `cpu`, `cuda`, and `cuda:N`. |
| `--batch-size` | `32` | Training and inference batch size. |
| `--image-size H W` | `224 224` | Input image height and width. |
| `--backbone` | `resnet18` | Backbone name. |
| `--sampling-ratio` | `0.1` | PatchCore coreset sampling ratio only. |
| `--num-neighbors` | `9` | PatchCore nearest-neighbor count only. |
| `--seed` | `42` | PaDiM feature-selection seed only. |
| `--output-dir` | `outputs/results` | Single-run JSON and CSV directory. |
| `--visualize` | disabled | Also produce heatmaps and summary charts. |
| `--num-samples` | `8` | Number of heatmap samples when visualization is enabled. |
| `--viz-output-dir` | `outputs/visualizations` | Visualization directory. |

Examples:

```bash
python scripts/run_benchmark.py --model dummy --category transistor --device cpu --dataset-root data/mvtec-ad
python scripts/run_benchmark.py --model patchcore --category transistor --device cuda:0 --dataset-root D:\datasets\mvtec-ad --backbone resnet18 --sampling-ratio 0.1 --num-neighbors 9
python scripts/run_benchmark.py --model padim --category transistor --device cuda:0 --dataset-root D:\datasets\mvtec-ad --backbone resnet18 --seed 42
```

`--seed` only affects PaDiM. `--sampling-ratio` and `--num-neighbors` only affect PatchCore.

## 7. Outputs

Single-run output structure:

```text
outputs/results/
├── <Model>_<category>_<run-id>_<timestamp>.json
└── benchmark_summary.csv

outputs/visualizations/
├── <model>_<category>_metrics.png
├── <model>_<category>_runtime.png
└── <category>/<run_id first 8 characters>/
    └── *_sample_*.png                 # four-panel anomaly heatmaps
```

The metrics and runtime charts are located at the root of `outputs/visualizations/`. Only anomaly heatmaps are placed under `<category>/<run_id first 8 characters>/`.

Batch output has the same layout under `outputs/full/`:

```text
outputs/full/
├── results/
│   ├── <Model>_<category>_<run-id>_<timestamp>.json
│   ├── benchmark_summary.csv
│   └── failed.txt                     # created only when a run fails
├── visualizations/
│   ├── <model>_<category>_metrics.png
│   ├── <model>_<category>_runtime.png
│   └── <category>/<run_id first 8 characters>/*_sample_*.png
└── summary/
    ├── model_category_matrix.csv
    ├── model_summary.csv
    ├── model_comparison.png
    └── missing_experiments.json
```

JSON files contain run metadata, model/device configuration, metrics, and timing. CSV files provide tabular records and aggregation. Charts compare metrics or runtime, while heatmaps show the input image, ground-truth mask, predicted anomaly map, and overlay.

## 8. Results

The recorded 15-category summary is available in [`docs/results/model_summary.csv`](docs/results/model_summary.csv), and the complete per-category records are in [`docs/results/model_category_matrix.csv`](docs/results/model_category_matrix.csv).

![Model comparison](docs/results/model_comparison.png)

| Model | Categories | Image AUROC | Image AP | Pixel AUROC | Pixel AP | Training (s) | Inference (s) |
|---|---:|---:|---:|---:|---:|---:|---:|
| PatchCore | 15 | 0.971 | 0.990 | 0.974 | 0.511 | 812.45 | 73.42 |
| PaDiM | 15 | 0.897 | 0.946 | 0.960 | 0.398 | 100.02 | 46.62 |

These results used ResNet-18 with 224x224 inputs on an RTX 3060 Laptop. PatchCore used `layer2`/`layer3`; PaDiM used `layer1`/`layer2`/`layer3`. Each model/category combination was run once, and timing is provided for reference only.

For a random baseline, Image AUROC and Pixel AUROC are 0.5. Image AP is approximately 0.72 for this dataset prevalence. Pixel AP equals the defective-pixel proportion for each category when pixel scores are random.

## 9. Adding a Model

To add a model:

1. Implement an adapter under `src/benchmark/models/` conforming to `BaseModel` (`fit`, optional `fit_batches`, and `predict`).
2. Add the model choice, constructor branch, configuration metadata, and display name to `scripts/run_benchmark.py`.
3. Add the model key and display name to `MODELS` in `scripts/run_batch_benchmark.py`.
4. Add tests for fitting, prediction shapes, CLI configuration, export fields, and batch selection.

## 10. Testing

Run the complete suite with:

```bash
python -m pytest -o pythonpath=src
```

On 2026-12-27, the complete suite collected and passed **116 tests** with **2 dependency FutureWarnings**:

```text
====================== 116 passed, 2 warnings in 28.43s =======================
```

## 11. AI Usage

AI tools were used for development, review, and verification. Cline/Gemini provided coding and testing assistance; ChatGPT supported architecture and planning; Codex performed implementation review and verification; Antigravity supported code review and validation. The detailed history is in [`docs/AI_USAGE_LOG.md`](docs/AI_USAGE_LOG.md), and review reports are stored in [`docs/ai_reviews/`](docs/ai_reviews/).

## 12. Known Limitations

- PatchCore does not currently fix a random seed.
- Heatmaps cannot currently be regenerated independently from a saved run; the benchmark must be run with `--visualize`.
- `configs/default.yaml` exists but is not consumed by the current program path.
