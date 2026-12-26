import os
import csv
import json
import tempfile
import pytest
from pathlib import Path
import numpy as np

from benchmark.utils.exporter import save_experiment_results

@pytest.fixture
def temp_output_dir():
    with tempfile.TemporaryDirectory() as tmpdir:
        yield tmpdir

def test_exporter_normal_json_and_csv(temp_output_dir):
    """Verify normal JSON and CSV output generation with all fields."""
    results = {
        "image_auroc": 0.9512,
        "image_ap": 0.9623,
        "pixel_auroc": 0.9734,
        "pixel_ap": 0.9845,
        "training_time": 12.34,
        "inference_time": 1.23,
    }
    config = {
        "backbone": "resnet18",
        "layers": ("layer2", "layer3"),
        "image_size": (224, 224),
        "batch_size": 32,
        "sampling_ratio": 0.1,
        "num_neighbors": 9,
    }

    paths = save_experiment_results(
        results=results,
        model_name="PatchCore",
        dataset_name="MVTec-AD",
        category="transistor",
        device="cuda",
        gpu_name="NVIDIA GeForce RTX 5090",
        config=config,
        output_dir=temp_output_dir,
    )

    json_path = Path(paths["json_path"])
    csv_path = Path(paths["csv_path"])

    assert json_path.exists()
    assert csv_path.exists()

    # Verify JSON content
    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    assert data["model"] == "PatchCore"
    assert data["dataset"] == "MVTec-AD"
    assert data["category"] == "transistor"
    assert data["device"] == "cuda"
    assert data["gpu"] == "NVIDIA GeForce RTX 5090"
    assert data["config"]["backbone"] == "resnet18"
    assert data["config"]["layers"] == ["layer2", "layer3"] # Tuple converted to list in JSON
    assert data["metrics"]["image_auroc"] == pytest.approx(0.9512)
    assert data["timing"]["training_time"] == pytest.approx(12.34)

def test_exporter_csv_append_multiple(temp_output_dir):
    """Verify that multiple experiment runs append rows to CSV without overwriting."""
    results1 = {"image_auroc": 0.9, "image_ap": 0.9, "pixel_auroc": 0.9, "pixel_ap": 0.9, "training_time": 1.0, "inference_time": 0.1}
    results2 = {"image_auroc": 0.95, "image_ap": 0.95, "pixel_auroc": 0.95, "pixel_ap": 0.95, "training_time": 2.0, "inference_time": 0.2}

    save_experiment_results(results=results1, model_name="ModelA", category="bottle", output_dir=temp_output_dir)
    save_experiment_results(results=results2, model_name="ModelB", category="cable", output_dir=temp_output_dir)

    csv_path = Path(temp_output_dir) / "benchmark_summary.csv"
    assert csv_path.exists()

    with open(csv_path, "r", encoding="utf-8") as f:
        reader = list(csv.DictReader(f))

    assert len(reader) == 2
    assert reader[0]["model"] == "ModelA"
    assert reader[0]["category"] == "bottle"
    assert reader[1]["model"] == "ModelB"
    assert reader[1]["category"] == "cable"

def test_exporter_missing_optional_fields(temp_output_dir):
    """Verify exporter handles missing optional fields (gpu, config) gracefully."""
    results = {"image_auroc": 0.8, "image_ap": 0.8, "pixel_auroc": 0.8, "pixel_ap": 0.8, "training_time": 0.5, "inference_time": 0.05}

    paths = save_experiment_results(
        results=results,
        model_name="DummyModel",
        category="grid",
        device="cpu",
        gpu_name=None,
        config=None,
        output_dir=temp_output_dir,
    )

    with open(paths["json_path"], "r", encoding="utf-8") as f:
        data = json.load(f)

    assert data["gpu"] is None
    assert data["config"] == {}

def test_exporter_auto_create_output_dir():
    """Verify exporter automatically creates output directory if it does not exist."""
    with tempfile.TemporaryDirectory() as tmpdir:
        sub_dir = os.path.join(tmpdir, "nested", "outputs", "results")
        results = {"image_auroc": 0.5, "image_ap": 0.5, "pixel_auroc": 0.5, "pixel_ap": 0.5, "training_time": 0.1, "inference_time": 0.01}

        paths = save_experiment_results(results=results, model_name="TestModel", output_dir=sub_dir)
        assert Path(paths["json_path"]).exists()
        assert Path(paths["csv_path"]).exists()

def test_exporter_json_does_not_overwrite(temp_output_dir):
    """Verify that multiple experiment JSON files are unique and do not overwrite each other."""
    results = {"image_auroc": 0.5, "image_ap": 0.5, "pixel_auroc": 0.5, "pixel_ap": 0.5, "training_time": 0.1, "inference_time": 0.01}

    paths1 = save_experiment_results(results=results, model_name="ModelA", category="capsule", output_dir=temp_output_dir)
    paths2 = save_experiment_results(results=results, model_name="ModelB", category="capsule", output_dir=temp_output_dir)

    assert paths1["json_path"] != paths2["json_path"]
    assert Path(paths1["json_path"]).exists()
    assert Path(paths2["json_path"]).exists()

def test_exporter_numpy_and_tuple_serialization(temp_output_dir):
    """Verify NumPy scalars and tuples in results/config are correctly serialized."""
    results = {
        "image_auroc": np.float32(0.99),
        "image_ap": np.float64(0.98),
        "pixel_auroc": np.float32(0.97),
        "pixel_ap": np.float64(0.96),
        "training_time": float(1.5),
        "inference_time": float(0.2),
    }
    config = {
        "image_size": (256, 256), # tuple
        "batch_size": np.int64(16), # numpy int
    }

    paths = save_experiment_results(
        results=results,
        model_name="NumPyModel",
        category="hazelnut",
        config=config,
        output_dir=temp_output_dir,
    )

def test_exporter_csv_compatibility_missing_run_id(temp_output_dir):
    """
    2. CSV 相容：既有 CSV 若沒有 run_id 欄，先備份為 .bak，
    再以新欄位重寫整份檔案，舊資料的 run_id 留空，之後才新增紀錄。
    不可讓欄位與標題錯位。
    """
    csv_path = Path(temp_output_dir) / "benchmark_summary.csv"
    bak_path = Path(temp_output_dir) / "benchmark_summary.csv.bak"

    # Write old CSV format without run_id
    old_fields = ["timestamp", "model", "category", "image_auroc"]
    old_rows = [
        {"timestamp": "2026-01-01T00:00:00Z", "model": "OldModel", "category": "transistor", "image_auroc": "0.90"}
    ]
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=old_fields)
        writer.writeheader()
        writer.writerow(old_rows[0])

    assert not bak_path.exists()

    # Save new experiment result which triggers CSV backup and migration
    results = {"image_auroc": 0.95, "image_ap": 0.95, "pixel_auroc": 0.95, "pixel_ap": 0.95, "training_time": 1.0, "inference_time": 0.1}
    paths = save_experiment_results(results=results, model_name="NewModel", category="transistor", output_dir=temp_output_dir)

    assert bak_path.exists()

    # Verify backup content
    with open(bak_path, "r", encoding="utf-8") as f:
        bak_reader = list(csv.DictReader(f))
    assert len(bak_reader) == 1
    assert "run_id" not in bak_reader[0]
    assert bak_reader[0]["model"] == "OldModel"

    # Verify migrated and updated CSV content
    with open(csv_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        fieldnames = reader.fieldnames
        rows = list(reader)

    assert fieldnames[0] == "run_id"
    assert len(rows) == 2

    # Old row: run_id should be empty, fields must not misalign
    assert rows[0]["run_id"] == ""
    assert rows[0]["model"] == "OldModel"
    assert rows[0]["category"] == "transistor"
    assert rows[0]["image_auroc"] == "0.90"

    # New row: run_id populated, fields correct
    assert rows[1]["run_id"] != ""
    assert rows[1]["model"] == "NewModel"
    assert rows[1]["image_auroc"] == "0.95"

    with open(paths["json_path"], "r", encoding="utf-8") as f:
        data = json.load(f)

    assert data["metrics"]["image_auroc"] == pytest.approx(0.95, abs=1e-5)


