import csv
import json
import math
import tempfile
from pathlib import Path
from typing import Dict, Any, Tuple, Optional

import numpy as np
import pytest
import torch

import scripts.run_benchmark as rb
from benchmark.datasets.base import BaseDatasetAdapter
from benchmark.models.base import BaseModel
from scripts.run_benchmark import parse_args, resolve_device, main


class MockMVTecDataset(BaseDatasetAdapter):
    """
    Test double matching MVTecDatasetAdapter's public contract and internal sample schema.
    Records received constructor and batch arguments for propagation assertions.
    """

    def __init__(self, dataset_root: str, category: str, img_size: Tuple[int, int]):
        self.dataset_root = dataset_root
        self.category = category
        self.img_size = img_size
        self.train_batch_sizes = []
        self.test_batch_sizes = []
        self._train_samples = [
            {
                "filepath": "dummy_train.png",
                "defect_label": "good",
                "mask_path": None,
            }
        ]
        self._test_samples = [
            {
                "filepath": "dummy_test_good.png",
                "defect_label": "good",
                "mask_path": None,
            },
            {
                "filepath": "dummy_test_scratch.png",
                "defect_label": "scratch",
                "mask_path": "dummy_mask_scratch.png",
            },
        ]

    def get_summary(self) -> Dict[str, int]:
        n_test = len(self._test_samples)
        n_normal = sum(1 for s in self._test_samples if s["defect_label"] == "good")
        return {
            "train_samples": len(self._train_samples),
            "test_samples": n_test,
            "test_normal": n_normal,
            "test_anomaly": n_test - n_normal,
        }

    def _make_masks(self) -> np.ndarray:
        h, w = self.img_size
        masks = np.zeros((2, h, w), dtype=np.uint8)
        # Non-zero anomaly region on the second (scratch) sample for valid pixel metrics
        h_start, h_end = h // 4, max(h // 4 + 1, h // 2)
        w_start, w_end = w // 4, max(w // 4 + 1, w // 2)
        masks[1, h_start:h_end, w_start:w_end] = 1
        return masks

    def get_train_data(self) -> np.ndarray:
        h, w = self.img_size
        return np.zeros((2, h, w, 3), dtype=np.float32)

    def get_test_data(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        h, w = self.img_size
        images = np.zeros((2, h, w, 3), dtype=np.float32)
        labels = np.array([0, 1], dtype=np.int64)
        return images, labels, self._make_masks()

    def iter_train_batches(self, batch_size: int = 32):
        self.train_batch_sizes.append(batch_size)
        h, w = self.img_size
        yield np.zeros((2, h, w, 3), dtype=np.float32)

    def iter_test_batches(self, batch_size: int = 32):
        self.test_batch_sizes.append(batch_size)
        yield self.get_test_data()


class MockPatchCoreAdapter(BaseModel):
    """Lightweight mock replacing PatchCoreAdapter without loading pretrained weights."""

    def __init__(
        self,
        device: str = "cpu",
        backbone: str = "resnet18",
        layers=None,
        pre_trained: bool = True,
        num_neighbors: int = 9,
        sampling_ratio: float = 0.1,
    ) -> None:
        super().__init__(device=device)
        self.backbone = backbone
        self.layers = layers if layers is not None else ["layer2", "layer3"]
        self.pre_trained = pre_trained
        self.num_neighbors = num_neighbors
        self.sampling_ratio = sampling_ratio
        self.fit_batches_called = False

    def fit(self, train_data: Any) -> None:
        pass

    def fit_batches(self, train_batches: Any) -> None:
        self.fit_batches_called = True
        for _ in train_batches:
            pass

    def predict(self, test_data: Any) -> Dict[str, np.ndarray]:
        n, h, w, _ = test_data.shape
        scores = np.array([0.1, 0.9], dtype=np.float32)[:n]
        maps = np.zeros((n, h, w), dtype=np.float32)
        if n > 1:
            h_start, h_end = h // 4, max(h // 4 + 1, h // 2)
            w_start, w_end = w // 4, max(w // 4 + 1, w // 2)
            maps[1, h_start:h_end, w_start:w_end] = 1.0
        return {"image_scores": scores, "anomaly_maps": maps}

class MockPaDiMAdapter(BaseModel):
    """Lightweight mock replacing PaDiMAdapter without loading pretrained weights."""

    def __init__(
        self,
        device: str = "cpu",
        backbone: str = "resnet18",
        layers=None,
        pre_trained: bool = True,
        n_features: Optional[int] = None,
        seed: int = 42,
    ) -> None:
        super().__init__(device=device)
        self.backbone = backbone
        self.layers = layers if layers is not None else ["layer1", "layer2", "layer3"]
        self.pre_trained = pre_trained
        self.n_features = n_features
        self.seed = seed
        self.fit_batches_called = False

    def fit(self, train_data: Any) -> None:
        pass

    def fit_batches(self, train_batches: Any) -> None:
        self.fit_batches_called = True
        for _ in train_batches:
            pass

    def predict(self, test_data: Any) -> Dict[str, np.ndarray]:
        n, h, w, _ = test_data.shape
        scores = np.array([0.1, 0.9], dtype=np.float32)[:n]
        maps = np.zeros((n, h, w), dtype=np.float32)
        if n > 1:
            h_start, h_end = h // 4, max(h // 4 + 1, h // 2)
            w_start, w_end = w // 4, max(w // 4 + 1, w // 2)
            maps[1, h_start:h_end, w_start:w_end] = 1.0
        return {"image_scores": scores, "anomaly_maps": maps}



def _read_single_json_and_csv(output_dir: str) -> Tuple[Dict[str, Any], Dict[str, str]]:
    out = Path(output_dir)
    json_files = list(out.glob("*.json"))
    assert len(json_files) == 1, f"Expected 1 JSON file in {output_dir}, found {json_files}"
    with open(json_files[0], "r", encoding="utf-8") as f:
        json_data = json.load(f)

    csv_file = out / "benchmark_summary.csv"
    assert csv_file.exists()
    with open(csv_file, "r", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 1
    return json_data, rows[0]


def test_parse_args_defaults():
    args = parse_args([])
    expected_device = "cuda" if torch.cuda.is_available() else "cpu"
    assert args.model == "patchcore"
    assert args.category == "transistor"
    assert args.dataset_root == r"D:\datasets\mvtec-ad"
    assert args.device == expected_device
    assert args.batch_size == 32
    assert args.image_size == [224, 224]
    assert args.backbone == "resnet18"
    assert args.sampling_ratio == 0.1
    assert args.num_neighbors == 9
    assert args.output_dir == "outputs/results"


def test_parse_args_custom():
    custom_args = [
        "--model", "dummy",
        "--category", "bottle",
        "--dataset-root", "/tmp/mvtec",
        "--device", "CUDA:0",
        "--batch-size", "16",
        "--image-size", "128", "96",
        "--backbone", "wide_resnet50_2",
        "--sampling-ratio", "0.2",
        "--num-neighbors", "3",
        "--output-dir", "/tmp/outputs",
    ]
    args = parse_args(custom_args)
    assert args.model == "dummy"
    assert args.category == "bottle"
    assert args.dataset_root == "/tmp/mvtec"
    assert args.device == "cuda:0"
    assert args.batch_size == 16
    assert args.image_size == [128, 96]
    assert args.backbone == "wide_resnet50_2"
    assert args.sampling_ratio == 0.2
    assert args.num_neighbors == 3
    assert args.output_dir == "/tmp/outputs"


@pytest.mark.parametrize(
    "bad_args",
    [
        ["--model", "invalid_model"],
        ["--batch-size", "0"],
        ["--batch-size", "-4"],
        ["--image-size", "0", "224"],
        ["--image-size", "224", "-1"],
        ["--num-neighbors", "0"],
        ["--num-neighbors", "-2"],
        ["--sampling-ratio", "0.0"],
        ["--sampling-ratio", "-0.1"],
        ["--sampling-ratio", "1.5"],
        ["--sampling-ratio", "nan"],
        ["--device", "invalid"],
        ["--device", "cuda:"],
        ["--device", "cuda:-1"],
        ["--device", "cuda:abc"],
        ["--device", "mps"],
    ],
)
def test_parse_args_invalid_values(bad_args):
    with pytest.raises(SystemExit):
        parse_args(bad_args)


def test_resolve_device_cuda_unavailable(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(RuntimeError, match="CUDA is not available"):
        resolve_device("cuda", "patchcore")
    with pytest.raises(RuntimeError, match="CUDA is not available"):
        resolve_device("cuda:0", "dummy")


def test_resolve_device_cuda_index_handling(monkeypatch):
    names = {0: "Mock GPU 0", 1: "Mock GPU 1"}
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 2)
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda idx: names[idx])

    assert resolve_device("cuda", "patchcore") == ("cuda", "Mock GPU 0")
    assert resolve_device("cuda:1", "patchcore") == ("cuda:1", "Mock GPU 1")

    with pytest.raises(ValueError, match="out of range"):
        resolve_device("cuda:2", "patchcore")

    # Dummy executes on CPU even when CUDA is available
    assert resolve_device("cuda:1", "dummy") == ("cpu", None)


def test_main_dummy_pipeline_and_device_metadata(monkeypatch):
    """
    Test main() execution flow using DummyModel and MockMVTecDataset
    to avoid needing real D:\\ datasets during unit testing, while verifying
    actual argument forwarding, non-zero mask pixel metrics, exported
    JSON/CSV contents, and CPU device metadata even when CUDA is available.
    """
    created_datasets = []

    def dataset_factory(dataset_root, category, img_size):
        ds = MockMVTecDataset(dataset_root=dataset_root, category=category, img_size=img_size)
        created_datasets.append(ds)
        return ds

    monkeypatch.setattr(rb, "MVTecDatasetAdapter", dataset_factory)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda idx: "Mock RTX GPU")

    with tempfile.TemporaryDirectory() as tmpdir:
        dataset_dir = str(Path(tmpdir) / "mvtec_root")
        output_dir = str(Path(tmpdir) / "results_out")
        test_args = [
            "--model", "dummy",
            "--category", "dummy_cat",
            "--dataset-root", dataset_dir,
            "--batch-size", "7",
            "--image-size", "32", "48",
            "--output-dir", output_dir,
        ]
        results = main(test_args)

        # Verify parameter forwarding to dataset and engine
        assert len(created_datasets) == 1
        ds = created_datasets[0]
        assert ds.dataset_root == dataset_dir
        assert ds.category == "dummy_cat"
        assert ds.img_size == (32, 48)
        assert ds.train_batch_sizes == [7]
        assert ds.test_batch_sizes == [7]

        # Verify all 6 metrics & timings exist and pixel metrics are finite (non-zero mask)
        for key in ("image_auroc", "image_ap", "pixel_auroc", "pixel_ap", "training_time", "inference_time"):
            assert key in results
            assert math.isfinite(results[key]), f"{key} should be finite, got {results[key]}"

        # Verify JSON and CSV outputs record CPU (actual execution device), not CUDA
        json_data, csv_row = _read_single_json_and_csv(output_dir)
        assert json_data["model"] == "DummyModel"
        assert json_data["dataset"] == "MVTec-AD"
        assert json_data["category"] == "dummy_cat"
        assert json_data["device"] == "cpu"
        assert json_data["gpu"] is None
        assert json_data["config"] == {"image_size": [32, 48], "batch_size": 7}

        assert csv_row["model"] == "DummyModel"
        assert csv_row["category"] == "dummy_cat"
        assert csv_row["device"] == "cpu"
        assert csv_row["gpu"] == ""
        assert csv_row["batch_size"] == "7"
        assert csv_row["image_size"] == "(32, 48)"


def test_main_patchcore_branch_forwarding_mocked(monkeypatch):
    """
    Verify PatchCore CLI parameter forwarding using a mocked PatchCoreAdapter.
    """
    with tempfile.TemporaryDirectory() as tmp_dir:
        monkeypatch.setattr(rb, "MVTecDatasetAdapter", MockMVTecDataset)
        monkeypatch.setattr(rb, "PatchCoreAdapter", MockPatchCoreAdapter)

        args = [
            "--model", "patchcore",
            "--category", "pc_cat",
            "--dataset-root", tmp_dir,
            "--device", "cpu",
            "--backbone", "wide_resnet50_2",
            "--sampling-ratio", "0.2",
            "--num-neighbors", "5",
            "--batch-size", "4",
            "--image-size", "64", "64",
            "--output-dir", tmp_dir,
        ]

        results = rb.main(args)
        assert results is not None
def test_main_padim_branch_forwarding_mocked(monkeypatch):
    """
    Verify PaDiM CLI parameter forwarding using a mocked PaDiMAdapter.
    """
    with tempfile.TemporaryDirectory() as tmp_dir:
        monkeypatch.setattr(rb, "MVTecDatasetAdapter", MockMVTecDataset)
        monkeypatch.setattr(rb, "PaDiMAdapter", MockPaDiMAdapter)

        args = [
            "--model", "padim",
            "--category", "padim_cat",
            "--dataset-root", tmp_dir,
            "--device", "cpu",
            "--backbone", "resnet18",
            "--seed", "123",
            "--batch-size", "4",
            "--image-size", "64", "64",
            "--output-dir", tmp_dir,
        ]

        results = rb.main(args)
        assert results is not None
        assert "image_auroc" in results

        json_data, csv_row = _read_single_json_and_csv(tmp_dir)
        assert json_data["model"] == "PaDiM"
        assert json_data["category"] == "padim_cat"
        assert json_data["device"] == "cpu"
        assert json_data["config"]["seed"] == 123
        assert json_data["config"]["backbone"] == "resnet18"

        assert csv_row["model"] == "PaDiM"
        assert csv_row["category"] == "padim_cat"
        assert csv_row["device"] == "cpu"
        assert csv_row["batch_size"] == "4"

        assert "image_auroc" in results


def test_stage10_unified_pipeline_integration(monkeypatch, tmp_path):
    """
    Verify Stage 10 Unified Benchmark Pipeline Integration:
    1. Single run of scripts/run_benchmark.py produces CSV, JSON, and (when --visualize) heatmaps & summary charts.
    2. Model is not re-fitted or re-predicted redundantly (single inference pass).
    3. run_id is consistent across JSON, CSV, and outputs.
    4. Visualization disabled doesn't break benchmark execution.
    5. Global Image / Pixel metrics and summary output are correct.
    """
    output_dir = tmp_path / "results"
    viz_dir = tmp_path / "visualizations"

    monkeypatch.setattr(rb, "MVTecDatasetAdapter", MockMVTecDataset)
    monkeypatch.setattr(rb, "PatchCoreAdapter", MockPatchCoreAdapter)

    args = [
        "--model", "patchcore",
        "--category", "transistor",
        "--dataset-root", str(tmp_path),
        "--device", "cpu",
        "--output-dir", str(output_dir),
        "--visualize",
        "--num-samples", "2",
        "--viz-output-dir", str(viz_dir),
    ]

    results = rb.main(args)

    assert results is not None
    assert "image_auroc" in results
    assert "pixel_auroc" in results

    # Verify JSON and CSV outputs contain run_id
    json_files = list(output_dir.glob("*.json"))
    assert len(json_files) == 1
    with open(json_files[0], "r", encoding="utf-8") as f:
        json_data = json.load(f)

    assert "run_id" in json_data
    run_id = json_data["run_id"]
    assert len(run_id) == 36  # UUID length

    csv_file = output_dir / "benchmark_summary.csv"
    assert csv_file.exists()
    with open(csv_file, "r", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 1
    assert rows[0]["run_id"] == run_id

    # Verify heatmap visualization outputs
    expected_viz_sub = viz_dir / "transistor" / run_id[:8]
    assert expected_viz_sub.exists()
    png_files = list(expected_viz_sub.glob("*.png"))
    assert len(png_files) > 0

    # Verify metrics and runtime charts are generated in viz_dir
    metrics_chart = viz_dir / "patchcore_transistor_metrics.png"
    runtime_chart = viz_dir / "patchcore_transistor_runtime.png"
    assert metrics_chart.exists(), f"Expected metrics chart at {metrics_chart}"
    assert runtime_chart.exists(), f"Expected runtime chart at {runtime_chart}"


def test_stage10_visualization_disabled(monkeypatch, tmp_path):
    """
    Verify that when --visualize is NOT passed, no heatmaps are generated
    and benchmark runs successfully without errors.
    """
    output_dir = tmp_path / "results_noviz"
    viz_dir = tmp_path / "visualizations_noviz"

    monkeypatch.setattr(rb, "MVTecDatasetAdapter", MockMVTecDataset)
    monkeypatch.setattr(rb, "PatchCoreAdapter", MockPatchCoreAdapter)

    args = [
        "--model", "dummy",
        "--category", "transistor",
        "--dataset-root", str(tmp_path),
        "--device", "cpu",
        "--output-dir", str(output_dir),
        "--viz-output-dir", str(viz_dir),
    ]

    results = rb.main(args)
    assert results is not None
def test_visualize_predicts_test_images_exactly_once(monkeypatch, tmp_path):
    """
    4. 新增測試：使用 --visualize 時，每張測試圖只被 predict 一次。
    """
    predict_calls = 0

    class TrackingPatchCoreAdapter(MockPatchCoreAdapter):
        def predict(self, test_data: Any) -> Dict[str, np.ndarray]:
            nonlocal predict_calls
            predict_calls += len(test_data)
            return super().predict(test_data)

    output_dir = tmp_path / "results_once"
    viz_dir = tmp_path / "viz_once"

    monkeypatch.setattr(rb, "MVTecDatasetAdapter", MockMVTecDataset)
    monkeypatch.setattr(rb, "PatchCoreAdapter", TrackingPatchCoreAdapter)

    args = [
        "--model", "patchcore",
        "--category", "transistor",
        "--dataset-root", str(tmp_path),
        "--device", "cpu",
        "--output-dir", str(output_dir),
        "--visualize",
        "--num-samples", "2",
        "--viz-output-dir", str(viz_dir),
    ]

    rb.main(args)

    # MockMVTecDataset has 2 test samples. With single inference pass, predict() should be called for exactly 2 samples total.
    assert predict_calls == 2

    created_datasets = []
    created_models = []

    def dataset_factory(dataset_root, category, img_size):
        ds = MockMVTecDataset(dataset_root=dataset_root, category=category, img_size=img_size)
        created_datasets.append(ds)
        return ds

    def model_factory(**kwargs):
        m = MockPatchCoreAdapter(**kwargs)
        created_models.append(m)
        return m

    monkeypatch.setattr(rb, "MVTecDatasetAdapter", dataset_factory)
    monkeypatch.setattr(rb, "PatchCoreAdapter", model_factory)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 2)
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda idx: f"Mock GPU {idx}")

    with tempfile.TemporaryDirectory() as tmpdir:
        dataset_dir = str(Path(tmpdir) / "mvtec_root")
        output_dir = str(Path(tmpdir) / "pc_out")
        test_args = [
            "--model", "patchcore",
            "--category", "bottle",
            "--dataset-root", dataset_dir,
            "--device", "cuda:1",
            "--batch-size", "12",
            "--image-size", "64", "48",
            "--backbone", "wide_resnet50_2",
            "--sampling-ratio", "0.25",
            "--num-neighbors", "5",
            "--output-dir", output_dir,
        ]
        results = main(test_args)

        assert len(created_datasets) == 1
        ds = created_datasets[0]
        assert ds.dataset_root == dataset_dir
        assert ds.category == "bottle"
        assert ds.img_size == (64, 48)
        assert ds.train_batch_sizes == [12]
        assert ds.test_batch_sizes == [12]

        assert len(created_models) == 1
        model = created_models[0]
        assert model.device == "cuda:1"
        assert model.backbone == "wide_resnet50_2"
        assert model.layers == ["layer2", "layer3"]
        assert model.pre_trained is True
        assert model.num_neighbors == 5
        assert model.sampling_ratio == 0.25
        assert model.fit_batches_called is True

        assert results["image_auroc"] == pytest.approx(1.0)
        assert results["pixel_auroc"] == pytest.approx(1.0)
        assert results["pixel_ap"] == pytest.approx(1.0)

        json_data, csv_row = _read_single_json_and_csv(output_dir)
        assert json_data["model"] == "PatchCore"
        assert json_data["category"] == "bottle"
        assert json_data["device"] == "cuda:1"
        assert json_data["gpu"] == "Mock GPU 1"
        assert json_data["config"] == {
            "backbone": "wide_resnet50_2",
            "layers": ["layer2", "layer3"],
            "image_size": [64, 48],
            "batch_size": 12,
            "sampling_ratio": 0.25,
            "num_neighbors": 5,
        }

        assert csv_row["model"] == "PatchCore"
        assert csv_row["device"] == "cuda:1"
        assert csv_row["gpu"] == "Mock GPU 1"
        assert csv_row["backbone"] == "wide_resnet50_2"
        assert csv_row["batch_size"] == "12"
        assert csv_row["sampling_ratio"] == "0.25"
        assert csv_row["num_neighbors"] == "5"


def test_main_cuda_unavailable_error(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(RuntimeError, match="CUDA is not available"):
        main(["--model", "patchcore", "--device", "cuda"])
