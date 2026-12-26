# MVTec AD Benchmark Pipeline

A robust benchmarking and evaluation framework for unsupervised industrial anomaly detection using the MVTec Anomaly Detection (MVTec-AD) dataset and state-of-the-art models (such as **PatchCore** and **Dummy** baseline).

---

## 1. Project Overview

The **MVTec-AD Benchmark Pipeline** provides a standardized, reproducible, and modular evaluation framework for unsupervised anomaly detection and localization algorithms. 

### Key Objectives
- **Standardized Benchmarking:** Unified evaluation engine measuring Image-level AUROC, Image-level AP, Pixel-level AUROC, Pixel-level AP, and runtime latency.
- **Model Comparison:** Seamlessly swap or compare anomaly detection models (e.g., Random/Dummy baseline, PatchCore with PyTorch/Anomalib integration).
- **End-to-End Automation:** CLI execution, automated result export (`.json` and `.csv`), summary tables, and publication-ready 300 DPI visualization generation.

---

## 2. System Architecture

The data flow through the pipeline is structured as follows:

```text
Dataset Adapter (MVTec-AD / Dummy)
       │
       ▼ (Batched Generator / Numpy Arrays)
Model Interface (PatchCore / Dummy Model)
       │
       ▼ (Anomaly Scores, Predicted Maps, Latency)
Evaluation Engine
       │
       ├─► Evaluation Metrics (Image/Pixel AUROC & AP)
       │
       └─► Exporter (JSON & CSV records in outputs/results/)
                     │
                     ├─► Summary Script (`summarize_results.py`)
                     │
                     └─► Visualization Generator (`visualize_results.py` ──► 300 DPI PNGs)
```

---

## 3. Environment Setup

This project requires Python 3.11 inside a Conda virtual environment named `mvtec-benchmark`.

### Step 3.1: Create & Activate Conda Environment
```bash
conda create -n mvtec-benchmark python=3.11 -y
conda activate mvtec-benchmark
```

### Step 3.2: Install Dependencies
Install all required packages from `requirements.txt`:
```bash
pip install -r requirements.txt
```

---

## 4. Dataset Preparation

The pipeline supports the **MVTec-AD** dataset (provided by Voxel51 / official MVTec structure with `samples.json` manifest or standard folder hierarchy).

### 4.1 Directory Structure
Ensure your dataset root (default: `data/mvtec`) is structured as:
```text
data/mvtec/
├── samples.json               # Dataset manifest (optional / recommended)
├── transistor/                # Category name (e.g., transistor, bottle, hazelnut...)
│   ├── train/
│   │   └── good/              # Training normal images (.png)
│   ├── test/
│   │   ├── good/              # Test normal images
│   │   ├── crack/             # Test anomaly types
│   │   └── bent_lead/
│   └── ground_truth/          # Pixel-level binary anomaly masks
│       ├── crack/
│       │   └── 000_mask.png
│       └── bent_lead/
│           └── 000_mask.png
```

---

## 5. Execution

You can run benchmarks using either the unified CLI runner or python scripts.

### 5.1 Dummy Model Benchmark (CPU / Quick Test)
```bash
python scripts/run_benchmark.py --model dummy --category transistor --device cpu
```

### 5.2 PatchCore Benchmark (Real PyTorch / GPU)
```bash
python scripts/run_benchmark.py --model patchcore --category transistor --device cuda:0 --backbone wide_resnet50_2 --sampling-ratio 0.1
```

### 5.3 CLI Arguments Reference
- `--model`: Model type (`patchcore` or `dummy`, default: `patchcore`)
- `--category`: MVTec-AD category name (e.g., `transistor`, `bottle`, default: `transistor`)
- `--dataset-root`: Path to dataset root (default: `data/mvtec`)
- `--device`: Computing device (`cpu`, `cuda`, `cuda:0`, default: `cuda` if available else `cpu`)
- `--batch-size`: Batch size for feature extraction / inference (default: `32`)
- `--backbone`: CNN backbone for PatchCore (default: `wide_resnet50_2`)
- `--sampling-ratio`: Coreset sampling ratio for PatchCore memory bank (default: `0.1`)

---

## 6. Visualization & Summarization

### 6.1 Summarize Results
Print a readable console table summarizing experimental runs from CSV records:
```python
python scripts/summarize_results.py
```

### 6.2 Generate 300 DPI Visualizations
Produce publication-ready grouped bar charts (Metrics and Latency) with multi-run comparison support:
```bash
python scripts/visualize_results.py --model PatchCore --category transistor --output-dir outputs/visualizations
```
Generated charts will be saved as high-resolution (300 DPI) PNGs in `outputs/visualizations/`.

---

## 7. Results Output Structure

All experiment outputs are automatically logged to:
- **JSON Logs (`outputs/results/`):** Detailed per-experiment metadata, hyperparameters, metrics, and runtime statistics.
- **CSV Summary (`outputs/results/benchmark_summary.csv`):** Appended tabular records of all benchmark runs for easy comparison and aggregation.
- **Visualizations (`outputs/visualizations/`):** High-resolution metric comparison and latency bar charts (`.png`).

---

## 8. Testing & Validation

The codebase includes a comprehensive test suite (86 unit tests) covering datasets, models, metrics, engine, CLI, exporter, summarizer, and visualization.

### Run All Unit Tests
```bash
python -m pytest -o pythonpath=src -v
```
*(Current status: **86 passed, 100% success rate**)*

---

## 9. AI Tools & Usage Log

In accordance with project guidelines, AI tools were utilized under free-tier constraints with complete traceability recorded in `docs/AI_USAGE_LOG.md`:
- **Primary AI Assistant:** Cline (connected to Google Gemini API: Gemini 3.5 Flash Lite & Gemini 3.1 Flash Lite).
- **Supporting Tools:** ChatGPT (Architecture & planning discussions), Codex / Antigravity (Code reviews & verification).
- **Log Location:** `docs/AI_USAGE_LOG.md` (Table updated in Section 2).