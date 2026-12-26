import csv
import subprocess
import sys
from pathlib import Path

import pytest

from scripts.visualize_results import (
    REQUIRED_COLUMNS,
    filter_experiment_records,
    generate_visualizations,
    load_summary_csv,
    main,
    parse_args,
)


def _write_csv(path: Path, fieldnames, rows) -> str:
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    return str(path)


def _sample_rows():
    return [
        {
            "timestamp": "2026-12-25T17:52:30.572600+00:00",
            "model": "PatchCore",
            "dataset": "MVTec-AD",
            "category": "transistor",
            "device": "cuda",
            "gpu": "Mock GPU",
            "backbone": "resnet18",
            "layers": "['layer2', 'layer3']",
            "image_size": "(224, 224)",
            "batch_size": "32",
            "sampling_ratio": "0.1",
            "num_neighbors": "9",
            "image_auroc": "1.0",
            "image_ap": "1.0",
            "pixel_auroc": "0.9788",
            "pixel_ap": "0.6775",
            "training_time": "40.78",
            "inference_time": "4.09",
        },
        {
            "timestamp": "2026-12-25T16:46:45.974021+00:00",
            "model": "PatchCore",
            "dataset": "MVTec-AD",
            "category": "transistor",
            "device": "cuda",
            "gpu": "Mock GPU",
            "backbone": "resnet18",
            "layers": "['layer2', 'layer3']",
            "image_size": "(224, 224)",
            "batch_size": "32",
            "sampling_ratio": "0.1",
            "num_neighbors": "9",
            "image_auroc": "1.0",
            "image_ap": "1.0",
            "pixel_auroc": "0.9781",
            "pixel_ap": "0.6732",
            "training_time": "42.28",
            "inference_time": "5.10",
        },
        {
            "timestamp": "2026-12-25T18:00:00+00:00",
            "model": "DummyModel",
            "dataset": "MVTec-AD",
            "category": "bottle",
            "device": "cpu",
            "gpu": "",
            "backbone": "",
            "layers": "",
            "image_size": "(64, 64)",
            "batch_size": "16",
            "sampling_ratio": "",
            "num_neighbors": "",
            "image_auroc": "0.5",
            "image_ap": "0.5",
            "pixel_auroc": "0.5",
            "pixel_ap": "0.5",
            "training_time": "0.1",
            "inference_time": "0.05",
        },
    ]


@pytest.fixture
def sample_csv_path(tmp_path):
    fieldnames = list(_sample_rows()[0].keys())
    return _write_csv(tmp_path / "benchmark_summary.csv", fieldnames, _sample_rows())


def test_parse_args_defaults():
    args = parse_args([])
    assert args.model == "PatchCore"
    assert args.category == "transistor"
    assert args.output_dir == "outputs/visualizations"
    assert args.csv == "outputs/results/benchmark_summary.csv"


def test_load_summary_csv_and_filter_multi_run_order(sample_csv_path):
    records = load_summary_csv(sample_csv_path)
    assert len(records) == 3

    # Case-insensitive filter, sorted chronologically so Run 1 is earlier than Run 2
    filtered = filter_experiment_records(records, model="patchcore", category="TRANSISTOR")
    assert len(filtered) == 2
    assert filtered[0]["timestamp"] < filtered[1]["timestamp"]
    assert filtered[0]["training_time"] == "42.28"
    assert filtered[1]["training_time"] == "40.78"


def test_generate_visualizations_creates_high_res_pngs_for_multi_run(sample_csv_path, tmp_path):
    out_dir = tmp_path / "charts"
    result = generate_visualizations(
        csv_path=sample_csv_path,
        model="PatchCore",
        category="transistor",
        output_dir=str(out_dir),
    )

    assert result["num_runs"] == 2
    metrics_path = Path(result["metrics_path"])
    runtime_path = Path(result["runtime_path"])
    assert metrics_path.is_file()
    assert runtime_path.is_file()
    assert metrics_path.name == "patchcore_transistor_metrics.png"
    assert runtime_path.name == "patchcore_transistor_runtime.png"

    # Verify PNG signature and non-trivial file size
    for png_path in (metrics_path, runtime_path):
        data = png_path.read_bytes()
        assert data[:8] == b"\x89PNG\r\n\x1a\n"
        assert len(data) > 10_000


def test_main_cli_single_run_filtering(sample_csv_path, tmp_path):
    out_dir = tmp_path / "dummy_charts"
    result = main(
        [
            "--model", "DummyModel",
            "--category", "bottle",
            "--csv", sample_csv_path,
            "--output-dir", str(out_dir),
        ]
    )
    assert result["num_runs"] == 1
    assert Path(result["metrics_path"]).name == "dummymodel_bottle_metrics.png"
    assert Path(result["runtime_path"]).name == "dummymodel_bottle_runtime.png"
    assert Path(result["metrics_path"]).is_file()
    assert Path(result["runtime_path"]).is_file()


def test_missing_csv_raises_clear_error(tmp_path):
    missing = tmp_path / "does_not_exist.csv"
    with pytest.raises(FileNotFoundError, match="not found"):
        generate_visualizations(csv_path=str(missing), output_dir=str(tmp_path / "out"))


def test_empty_csv_raises_clear_error(tmp_path):
    empty_csv = tmp_path / "empty.csv"
    empty_csv.write_text("", encoding="utf-8")
    with pytest.raises(ValueError, match="empty or missing header"):
        load_summary_csv(str(empty_csv))


def test_missing_required_columns_raises_clear_error(tmp_path):
    bad_csv = _write_csv(
        tmp_path / "missing_cols.csv",
        ["timestamp", "model", "category", "image_auroc"],
        [{"timestamp": "2026-12-25T00:00:00+00:00", "model": "PatchCore", "category": "transistor", "image_auroc": "1.0"}],
    )
    with pytest.raises(ValueError, match="missing required columns"):
        load_summary_csv(bad_csv)


def test_no_matching_records_after_filter_raises_error(sample_csv_path, tmp_path):
    out_dir = tmp_path / "out"
    with pytest.raises(ValueError, match="No experiment records found"):
        generate_visualizations(
            csv_path=sample_csv_path,
            model="PatchCore",
            category="screw",
            output_dir=str(out_dir),
        )
    assert not out_dir.exists()


def test_invalid_numeric_value_raises_without_writing_outputs(tmp_path):
    rows = [_sample_rows()[0].copy()]
    rows[0]["pixel_ap"] = "not_a_number"
    bad_csv = _write_csv(tmp_path / "bad_num.csv", REQUIRED_COLUMNS, [
        {k: rows[0][k] for k in REQUIRED_COLUMNS}
    ])
    out_dir = tmp_path / "out"
    with pytest.raises(ValueError, match="Invalid numeric value for 'pixel_ap'"):
        generate_visualizations(
            csv_path=bad_csv,
            model="PatchCore",
            category="transistor",
            output_dir=str(out_dir),
        )
    assert not out_dir.exists()


def test_nan_metric_renders_without_error(tmp_path):
    row = {k: _sample_rows()[0][k] for k in REQUIRED_COLUMNS}
    row["pixel_auroc"] = "nan"
    csv_path = _write_csv(tmp_path / "nan_metric.csv", REQUIRED_COLUMNS, [row])
    out_dir = tmp_path / "out"
    result = generate_visualizations(
        csv_path=csv_path,
        model="PatchCore",
        category="transistor",
        output_dir=str(out_dir),
    )
    assert Path(result["metrics_path"]).is_file()
    assert Path(result["runtime_path"]).is_file()


def test_script_cli_error_exit_code(tmp_path):
    script_path = Path("scripts/visualize_results.py").resolve()
    proc = subprocess.run(
        [sys.executable, str(script_path), "--csv", str(tmp_path / "missing.csv")],
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 1
    assert "Error:" in proc.stderr
    assert "not found" in proc.stderr
