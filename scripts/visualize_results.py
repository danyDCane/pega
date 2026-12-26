"""Generate publication-ready Matplotlib charts from benchmark_summary.csv."""

import argparse
import csv
import math
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

DEFAULT_CSV_PATH = "outputs/results/benchmark_summary.csv"
DEFAULT_OUTPUT_DIR = "outputs/visualizations"
DEFAULT_MODEL = "PatchCore"
DEFAULT_CATEGORY = "transistor"

METRIC_COLUMNS: List[Tuple[str, str]] = [
    ("image_auroc", "Image AUROC"),
    ("image_ap", "Image AP"),
    ("pixel_auroc", "Pixel AUROC"),
    ("pixel_ap", "Pixel AP"),
]

RUNTIME_COLUMNS: List[Tuple[str, str]] = [
    ("training_time", "Training Time"),
    ("inference_time", "Inference Time"),
]

REQUIRED_COLUMNS: List[str] = (
    ["timestamp", "model", "category"]
    + [col for col, _ in METRIC_COLUMNS]
    + [col for col, _ in RUNTIME_COLUMNS]
)

# Colorblind-friendly palette from Matplotlib tab10
RUN_COLORS = plt.get_cmap("tab10").colors


def _slugify(value: str) -> str:
    slug = re.sub(r"[^a-zA-Z0-9]+", "_", value.strip().lower()).strip("_")
    return slug or "unknown"


def _format_run_label(run_index: int, timestamp: str) -> str:
    ts_clean = timestamp.strip().replace("T", " ")
    ts_short = ts_clean[:19] if ts_clean else ""
    if ts_short:
        return f"Run {run_index} ({ts_short})"
    return f"Run {run_index}"


def _parse_float(raw_value: Any, column: str, run_index: int, timestamp: str) -> float:
    if raw_value is None:
        raise ValueError(
            f"Missing value for required column '{column}' in run {run_index} (timestamp='{timestamp}')."
        )
    text = str(raw_value).strip()
    if not text:
        raise ValueError(
            f"Empty value for required column '{column}' in run {run_index} (timestamp='{timestamp}')."
        )
    try:
        value = float(text)
    except ValueError as exc:
        raise ValueError(
            f"Invalid numeric value for '{column}' in run {run_index} (timestamp='{timestamp}'): {raw_value!r}"
        ) from exc
    if math.isinf(value):
        raise ValueError(
            f"Infinite value for '{column}' in run {run_index} (timestamp='{timestamp}'): {raw_value!r}"
        )
    return value


def load_summary_csv(csv_path: str) -> List[Dict[str, str]]:
    """
    Load benchmark summary records from CSV and validate required columns.

    Raises:
        FileNotFoundError: If csv_path does not exist.
        ValueError: If CSV header is missing or lacks required columns.
    """
    path = Path(csv_path)
    if not path.is_file():
        raise FileNotFoundError(f"Summary CSV file not found: {path}")

    with open(path, "r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        if not reader.fieldnames:
            raise ValueError(f"Summary CSV file is empty or missing header row: {path}")

        missing_cols = [col for col in REQUIRED_COLUMNS if col not in reader.fieldnames]
        if missing_cols:
            raise ValueError(
                f"Summary CSV is missing required columns: {', '.join(missing_cols)}"
            )

        return list(reader)


def filter_experiment_records(
    records: List[Dict[str, str]],
    model: str,
    category: str,
) -> List[Dict[str, str]]:
    """
    Filter records by model and category (case-insensitive) and sort by timestamp
    so repeated runs remain ordered and distinguishable.
    """
    model_norm = model.strip().lower()
    category_norm = category.strip().lower()
    matched = [
        r
        for r in records
        if (r.get("model") or "").strip().lower() == model_norm
        and (r.get("category") or "").strip().lower() == category_norm
    ]
    matched.sort(key=lambda r: (r.get("timestamp") or "").strip())
    return matched


def _extract_series(
    records: List[Dict[str, str]],
    columns: List[Tuple[str, str]],
) -> List[List[float]]:
    series: List[List[float]] = []
    for idx, record in enumerate(records, start=1):
        ts = (record.get("timestamp") or "").strip()
        row_values = [
            _parse_float(record.get(col), col, idx, ts) for col, _ in columns
        ]
        series.append(row_values)
    return series


def _plot_grouped_bars(
    labels: List[str],
    series: List[List[float]],
    run_labels: List[str],
    title: str,
    subtitle: str,
    y_label: str,
    value_fmt: str,
    output_path: Path,
    y_limits: Optional[Tuple[float, float]] = None,
    y_ticks: Optional[List[float]] = None,
    dpi: int = 300,
) -> Path:
    n_groups = len(labels)
    n_runs = len(series)

    fig_width = max(7.2, 1.35 * n_groups + 0.55 * n_runs * min(n_groups, 2) + 1.5)
    fig_height = 5.4
    fig, ax = plt.subplots(figsize=(fig_width, fig_height))

    x = np.arange(n_groups)
    total_group_width = min(0.76, 0.28 * n_runs)
    bar_width = total_group_width / n_runs
    offsets = (np.arange(n_runs) - (n_runs - 1) / 2.0) * bar_width

    label_fontsize = 8 if n_runs <= 3 else max(6, 9 - n_runs // 2)
    max_finite_val = 0.0
    for run_values in series:
        for val in run_values:
            if not math.isnan(val) and val > max_finite_val:
                max_finite_val = val

    for run_idx, (run_values, run_label) in enumerate(zip(series, run_labels)):
        color = RUN_COLORS[run_idx % len(RUN_COLORS)]
        heights = [0.0 if math.isnan(v) else v for v in run_values]
        bars = ax.bar(
            x + offsets[run_idx],
            heights,
            width=bar_width * 0.92,
            label=run_label,
            color=color,
            edgecolor="white",
            linewidth=0.8,
            zorder=3,
        )
        for bar, raw_val in zip(bars, run_values):
            center_x = bar.get_x() + bar.get_width() / 2.0
            if math.isnan(raw_val):
                ax.text(
                    center_x,
                    0.02,
                    "N/A",
                    ha="center",
                    va="bottom",
                    fontsize=label_fontsize,
                    color="#666666",
                    zorder=4,
                )
            else:
                text_y = raw_val + (
                    0.015 if y_limits is not None else max(max_finite_val * 0.02, 0.02)
                )
                ax.text(
                    center_x,
                    text_y,
                    value_fmt.format(raw_val),
                    ha="center",
                    va="bottom",
                    fontsize=label_fontsize,
                    fontweight="normal",
                    color="#222222",
                    zorder=4,
                )

    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=10, fontweight="normal")
    ax.set_ylabel(y_label, fontsize=11, fontweight="normal")

    if y_limits is not None:
        ax.set_ylim(*y_limits)
    else:
        upper = max(max_finite_val * 1.18, 1.0)
        ax.set_ylim(0.0, upper)

    if y_ticks is not None:
        ax.set_yticks(y_ticks)

    ax.grid(axis="y", linestyle="--", alpha=0.45, zorder=0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    ax.set_title(f"{title}\n{subtitle}", fontsize=12, fontweight="bold", pad=16)

    legend_cols = min(n_runs, 2)
    ax.legend(
        title="Experimental Runs",
        title_fontsize=9,
        fontsize=9,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.14),
        ncol=legend_cols,
        frameon=True,
        edgecolor="#dddddd",
    )

    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=dpi, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return output_path


def generate_visualizations(
    csv_path: str = DEFAULT_CSV_PATH,
    model: str = DEFAULT_MODEL,
    category: str = DEFAULT_CATEGORY,
    output_dir: str = DEFAULT_OUTPUT_DIR,
) -> Dict[str, Any]:
    """
    Read benchmark_summary.csv, filter by model/category, and generate two high-DPI
    PNG charts (Metrics and Runtime) while preserving each individual run.
    """
    records = load_summary_csv(csv_path)
    filtered = filter_experiment_records(records, model=model, category=category)
    if not filtered:
        raise ValueError(
            f"No experiment records found for model='{model}', category='{category}' in '{csv_path}'."
        )

    # Validate and extract all numeric values before writing any files
    metric_series = _extract_series(filtered, METRIC_COLUMNS)
    runtime_series = _extract_series(filtered, RUNTIME_COLUMNS)

    display_model = (filtered[0].get("model") or model).strip()
    display_category = (filtered[0].get("category") or category).strip()
    run_labels = [
        _format_run_label(idx, r.get("timestamp") or "")
        for idx, r in enumerate(filtered, start=1)
    ]
    n_runs = len(filtered)
    run_word = "Run" if n_runs == 1 else "Runs"
    subtitle = f"Model: {display_model} | Category: {display_category} | {n_runs} {run_word}"

    out_dir = Path(output_dir)
    prefix = f"{_slugify(display_model)}_{_slugify(display_category)}"
    metrics_path = out_dir / f"{prefix}_metrics.png"
    runtime_path = out_dir / f"{prefix}_runtime.png"

    _plot_grouped_bars(
        labels=[label for _, label in METRIC_COLUMNS],
        series=metric_series,
        run_labels=run_labels,
        title=f"{display_model} ({display_category}) — Evaluation Metrics",
        subtitle=subtitle,
        y_label="Score",
        value_fmt="{:.4f}",
        output_path=metrics_path,
        y_limits=(0.0, 1.12),
        y_ticks=[0.0, 0.2, 0.4, 0.6, 0.8, 1.0],
        dpi=300,
    )

    _plot_grouped_bars(
        labels=[label for _, label in RUNTIME_COLUMNS],
        series=runtime_series,
        run_labels=run_labels,
        title=f"{display_model} ({display_category}) — Runtime",
        subtitle=subtitle,
        y_label="Time (seconds)",
        value_fmt="{:.2f} s",
        output_path=runtime_path,
        y_limits=None,
        y_ticks=None,
        dpi=300,
    )

    return {
        "metrics_path": str(metrics_path.resolve()),
        "runtime_path": str(runtime_path.resolve()),
        "num_runs": n_runs,
    }


def parse_args(args: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate Metrics and Runtime PNG charts from benchmark_summary.csv."
    )
    parser.add_argument(
        "--model",
        type=str,
        default=DEFAULT_MODEL,
        help=f"Model name to filter (default: {DEFAULT_MODEL}).",
    )
    parser.add_argument(
        "--category",
        type=str,
        default=DEFAULT_CATEGORY,
        help=f"MVTec-AD category to filter (default: {DEFAULT_CATEGORY}).",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=DEFAULT_OUTPUT_DIR,
        help=f"Directory to save generated PNG charts (default: {DEFAULT_OUTPUT_DIR}).",
    )
    parser.add_argument(
        "--csv",
        type=str,
        default=DEFAULT_CSV_PATH,
        help=f"Path to benchmark summary CSV (default: {DEFAULT_CSV_PATH}).",
    )
    return parser.parse_args(args)


def main(args: Optional[Sequence[str]] = None) -> Dict[str, Any]:
    parsed = parse_args(args)
    result = generate_visualizations(
        csv_path=parsed.csv,
        model=parsed.model,
        category=parsed.category,
        output_dir=parsed.output_dir,
    )
    print(f"Generated charts for {parsed.model} ({parsed.category}) across {result['num_runs']} run(s):")
    print(f"  Metrics Chart: {result['metrics_path']}")
    print(f"  Runtime Chart: {result['runtime_path']}")
    return result


if __name__ == "__main__":
    try:
        main()
    except (FileNotFoundError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        sys.exit(1)
