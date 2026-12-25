import csv
import tempfile
import pytest
from pathlib import Path

from scripts.summarize_results import load_summary_records, filter_records, print_summary_table

@pytest.fixture
def dummy_summary_csv():
    with tempfile.TemporaryDirectory() as tmpdir:
        csv_path = Path(tmpdir) / "benchmark_summary.csv"
        fieldnames = [
            "timestamp", "model", "dataset", "category", "device", "gpu",
            "backbone", "layers", "image_size", "batch_size", "sampling_ratio", "num_neighbors",
            "image_auroc", "image_ap", "pixel_auroc", "pixel_ap", "training_time", "inference_time"
        ]
        rows = [
            {
                "timestamp": "2026-12-25T10:00:00+00:00",
                "model": "PatchCore",
                "dataset": "MVTec-AD",
                "category": "transistor",
                "device": "cuda",
                "gpu": "RTX 5090",
                "backbone": "resnet18",
                "layers": "['layer2']",
                "image_size": "(224, 224)",
                "batch_size": "32",
                "sampling_ratio": "0.1",
                "num_neighbors": "9",
                "image_auroc": "0.9912",
                "image_ap": "0.9923",
                "pixel_auroc": "0.9834",
                "pixel_ap": "0.8545",
                "training_time": "15.5",
                "inference_time": "1.2",
            },
            {
                "timestamp": "2026-12-25T11:00:00+00:00",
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
                "image_auroc": "0.5000",
                "image_ap": "0.5000",
                "pixel_auroc": "0.5000",
                "pixel_ap": "0.5000",
                "training_time": "0.1",
                "inference_time": "0.05",
            },
        ]
        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)
        yield str(csv_path)

def test_load_summary_records(dummy_summary_csv):
    """Verify loading records from dummy CSV."""
    records = load_summary_records(dummy_summary_csv)
    assert len(records) == 2
    assert records[0]["model"] == "PatchCore"
    assert records[1]["model"] == "DummyModel"

def test_load_summary_records_missing_file():
    """Verify loading from non-existent CSV returns empty list without error."""
    records = load_summary_records("non_existent_summary_file.csv")
    assert records == []

def test_filter_records_by_model(dummy_summary_csv):
    """Verify filtering records by model name."""
    records = load_summary_records(dummy_summary_csv)
    filtered = filter_records(records, model="patchcore")
    assert len(filtered) == 1
    assert filtered[0]["model"] == "PatchCore"

def test_filter_records_by_category(dummy_summary_csv):
    """Verify filtering records by category."""
    records = load_summary_records(dummy_summary_csv)
    filtered = filter_records(records, category="bottle")
    assert len(filtered) == 1
    assert filtered[0]["category"] == "bottle"

def test_print_summary_table_single_model(capsys, dummy_summary_csv):
    """Verify summary notice when only one model exists in records."""
    records = load_summary_records(dummy_summary_csv)
    patchcore_records = filter_records(records, model="PatchCore")
    print_summary_table(patchcore_records)
    captured = capsys.readouterr()
    assert "Notice" in captured.out or "Summary contains records for only 1 model" in captured.out

def test_print_summary_table_empty(capsys):
    """Verify graceful message when printing empty records."""
    print_summary_table([])
    captured = capsys.readouterr()
    assert "No benchmark experiment records found" in captured.out
