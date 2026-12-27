import os
import sys
import argparse
import subprocess
import json
import csv
from pathlib import Path
from datetime import datetime, timezone
import math

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

MODELS = {"patchcore": "PatchCore", "padim": "PaDiM"}
CATEGORIES = [
    "bottle", "cable", "capsule", "carpet", "grid", "hazelnut", "leather",
    "metal_nut", "pill", "screw", "tile", "toothbrush", "transistor", "wood", "zipper"
]

def parse_args(args=None):
    parser = argparse.ArgumentParser(description="Batch Benchmark Runner & Aggregator")
    parser.add_argument("--models", type=str, nargs="+", default=list(MODELS.keys()))
    parser.add_argument("--categories", type=str, nargs="+", default=CATEGORIES)
    parser.add_argument("--dataset-root", type=str, default=None)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--output-dir", type=str, default="outputs/full/results")
    parser.add_argument("--viz-output-dir", type=str, default="outputs/full/visualizations")
    parser.add_argument("--summary-dir", type=str, default="outputs/full/summary")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--summary-only", action="store_true")
    return parser.parse_args(args)

def validate_inputs(models, categories):
    for m in models:
        if m not in MODELS:
            raise ValueError(f"Invalid model '{m}'. Allowed: {list(MODELS.keys())}")
    for c in categories:
        if c not in CATEGORIES:
            raise ValueError(f"Invalid category '{c}'. Allowed: {CATEGORIES}")

def find_latest_valid_json(output_dir: Path, model_val: str, category: str):
    if not output_dir.exists():
        return None, None
    json_files = list(output_dir.glob(f"{model_val}_{category}_*.json"))
    valid_records = []
    for jf in json_files:
        try:
            with open(jf, "r", encoding="utf-8") as f:
                data = json.load(f)
            if not isinstance(data, dict):
                print(f"Invalid JSON {jf.name}: root is not a dictionary")
                continue
            metrics, timing = data.get("metrics"), data.get("timing")
            if not isinstance(metrics, dict) or not isinstance(timing, dict):
                print(f"Invalid JSON {jf.name}: missing metrics or timing dict")
                continue
            valid = True
            reason = ""
            for rm in ["image_auroc", "image_ap", "pixel_auroc", "pixel_ap"]:
                val = metrics.get(rm)
                if val is None or (isinstance(val, float) and (math.isnan(val) or math.isinf(val))):
                    valid = False
                    reason = f"metric {rm} is None, NaN, or Inf"
                    break
            if not valid:
                print(f"Invalid JSON {jf.name}: {reason}")
                continue
            for rt in ["training_time", "inference_time"]:
                val = timing.get(rt)
                if val is None or (isinstance(val, float) and (math.isnan(val) or math.isinf(val))):
                    valid = False
                    reason = f"timing {rt} is None, NaN, or Inf"
                    break
            if not valid:
                print(f"Invalid JSON {jf.name}: {reason}")
                continue
            run_id = data.get("run_id") or (jf.stem.split("_")[2] if len(jf.stem.split("_")) > 2 else "unknown")
            ts = data.get("timestamp", "")
            valid_records.append((ts, jf, {
                "run_id": run_id, "timestamp": ts, "model": model_val, "category": category,
                "image_auroc": metrics["image_auroc"], "image_ap": metrics["image_ap"],
                "pixel_auroc": metrics["pixel_auroc"], "pixel_ap": metrics["pixel_ap"],
                "training_time": timing["training_time"], "inference_time": timing["inference_time"], "json_file": jf.name
            }))
        except Exception as e:
            print(f"Invalid JSON {jf.name}: parse error ({e})")
            continue
    if not valid_records:
        return None, None
    valid_records.sort(key=lambda x: x[0], reverse=True)
    return valid_records[0][1], valid_records[0][2]
def aggregate_results(models, categories, output_dir: Path, summary_dir: Path):
    summary_dir.mkdir(parents=True, exist_ok=True)
    matrix_rows = []
    missing_list = []
    total_runs = len(models) * len(categories)
    valid_count = 0
    model_stats = {m: {"runs": []} for m in models}
    
    for m in models:
        model_val = MODELS[m]
        for c in categories:
            jf, record = find_latest_valid_json(output_dir, model_val, c)
            if record is not None:
                matrix_rows.append({
                    "model": m, "model_name": model_val, "category": c, "run_id": record["run_id"],
                    "image_auroc": record["image_auroc"], "image_ap": record["image_ap"],
                    "pixel_auroc": record["pixel_auroc"], "pixel_ap": record["pixel_ap"],
                    "training_time": record["training_time"], "inference_time": record["inference_time"]
                })
                model_stats[m]["runs"].append(record)
                valid_count += 1
                if len(list(output_dir.glob(f"{model_val}_{c}_*.json"))) > 1:
                    print(f"Notice: Multiple JSON files found for {model_val} {c}, using latest timestamp.")
            else:
                missing_list.append({"model": m, "category": c})

    with open(summary_dir / "model_category_matrix.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=[
            "model", "model_name", "category", "run_id",
            "image_auroc", "image_ap", "pixel_auroc", "pixel_ap", "training_time", "inference_time"
        ])
        writer.writeheader()
        for row in matrix_rows:
            writer.writerow(row)

    summary_rows = []
    for m in models:
        model_val = MODELS[m]
        runs = model_stats[m]["runs"]
        n_cat = len(runs)
        if n_cat == 0:
            summary_rows.append({
                "model": m, "model_name": model_val, "n_categories": "",
                "image_auroc": "", "image_ap": "", "pixel_auroc": "", "pixel_ap": "",
                "training_time": "", "inference_time": ""
            })
        else:
            summary_rows.append({
                "model": m, "model_name": model_val, "n_categories": n_cat,
                "image_auroc": f"{sum(r['image_auroc'] for r in runs)/n_cat:.6f}",
                "image_ap": f"{sum(r['image_ap'] for r in runs)/n_cat:.6f}",
                "pixel_auroc": f"{sum(r['pixel_auroc'] for r in runs)/n_cat:.6f}",
                "pixel_ap": f"{sum(r['pixel_ap'] for r in runs)/n_cat:.6f}",
                "training_time": f"{sum(r['training_time'] for r in runs):.2f}",
                "inference_time": f"{sum(r['inference_time'] for r in runs):.2f}"
            })

    with open(summary_dir / "model_summary.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=[
            "model", "model_name", "n_categories", "image_auroc", "image_ap", "pixel_auroc", "pixel_ap", "training_time", "inference_time"
        ])
        writer.writeheader()
        for row in summary_rows:
            writer.writerow(row)

    with open(summary_dir / "missing_experiments.json", "w", encoding="utf-8") as f:
        json.dump(missing_list, f, indent=2)

    active_models = [m for m in models if len(model_stats[m]["runs"]) > 0]
    if active_models:
        fig, ax = plt.subplots(figsize=(10, 6))
        metrics_list = ["image_auroc", "image_ap", "pixel_auroc", "pixel_ap"]
        metric_labels = ["Image AUROC", "Image AP", "Pixel AUROC", "Pixel AP"]
        n_models = len(active_models)
        bar_width = 0.8 / n_models
        x = range(len(metrics_list))
        for i, m in enumerate(active_models):
            runs = model_stats[m]["runs"]
            n_cat = len(runs)
            means = [sum(r[mm] for r in runs) / n_cat for mm in metrics_list]
            offset = (i - n_models / 2.0 + 0.5) * bar_width
            bars = ax.bar([pos + offset for pos in x], means, width=bar_width, label=f"{MODELS.get(m, m)} (n={n_cat})")
            for bar in bars:
                height = bar.get_height()
                ax.annotate(f"{height:.3f}",
                            xy=(bar.get_x() + bar.get_width() / 2, height),
                            xytext=(0, 3),
                            textcoords="offset points",
                            ha='center', va='bottom', fontsize=8)

        ax.set_xticks(list(x))
        ax.set_xticklabels(metric_labels)
        ax.set_ylim(0, 1.15)
        ax.set_ylabel("Metric Score")
        ax.set_title("Model Comparison" + (" [INCOMPLETE]" if valid_count < total_runs else ""))
        ax.legend()
        plt.tight_layout()
        fig.savefig(summary_dir / "model_comparison.png", dpi=200, bbox_inches='tight')
        plt.close(fig)

    if valid_count < total_runs:
        print(f"結果不完整 {valid_count}/{total_runs}")
        for item in missing_list:
            print(f"缺少 model={item['model']}, category={item['category']}")
    else:
        print(f"所有結果完整 {valid_count}/{total_runs}")
    return valid_count == total_runs


def main(args=None):
    parsed = parse_args(args)
    try:
        validate_inputs(parsed.models, parsed.categories)
    except ValueError as e:
        print(e)
        sys.exit(1)

    proj_root = Path(__file__).resolve().parent.parent
    output_dir = proj_root / parsed.output_dir if not Path(parsed.output_dir).is_absolute() else Path(parsed.output_dir)
    viz_output_dir = proj_root / parsed.viz_output_dir if not Path(parsed.viz_output_dir).is_absolute() else Path(parsed.viz_output_dir)
    summary_dir = proj_root / parsed.summary_dir if not Path(parsed.summary_dir).is_absolute() else Path(parsed.summary_dir)
    
    execution_failures = []

    if not parsed.summary_only:
        total = len(parsed.models) * len(parsed.categories)
        idx = 0
        run_script = proj_root / "scripts" / "run_benchmark.py"
        try:
            for m in parsed.models:
                model_val = MODELS.get(m, m)
                for c in parsed.categories:
                    idx += 1
                    _, record = find_latest_valid_json(output_dir, model_val, c)
                    if not parsed.force and record is not None:
                        print(f"[{idx}/{total}] SKIP {m} / {c}")
                        continue
                    print(f"[{idx}/{total}] RUN {m} / {c}")
                    cmd = [
                        sys.executable, str(run_script),
                        "--model", m, "--category", c, "--visualize",
                        "--output-dir", str(output_dir), "--viz-output-dir", str(viz_output_dir)
                    ]
                    if parsed.dataset_root is not None:
                        cmd.extend(["--dataset-root", parsed.dataset_root])
                    if parsed.device is not None:
                        cmd.extend(["--device", parsed.device])
                    res = subprocess.run(cmd, cwd=str(proj_root))
                    if res.returncode != 0:
                        execution_failures.append({"model": m, "category": c, "returncode": res.returncode})
                        output_dir.mkdir(parents=True, exist_ok=True)
                        failed_txt = output_dir / "failed.txt"
                        with open(failed_txt, "a", encoding="utf-8") as ft:
                            ft.write(f"{datetime.now(timezone.utc).isoformat()} - model={m}, category={c}, returncode={res.returncode}\n")
        except KeyboardInterrupt:
            print("\n重新執行同一指令即可續跑")
            sys.exit(130)

    is_complete = aggregate_results(parsed.models, parsed.categories, output_dir, summary_dir)
    
    if execution_failures:
        print("本次執行失敗的組合:")
        for fail in execution_failures:
            print(f"  model={fail['model']}, category={fail['category']}, returncode={fail['returncode']}")
        sys.exit(1)

    sys.exit(0 if is_complete else 1)

if __name__ == "__main__":
    main()
