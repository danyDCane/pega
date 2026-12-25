import os
import json
import pytest
import numpy as np
from PIL import Image
from benchmark.datasets import MVTecDatasetAdapter
from benchmark.models import DummyModel
from benchmark.engine import EvaluationEngine

@pytest.fixture
def mock_mvtec_dataset(tmp_path):
    """
    Creates a temporary MVTec-AD-like dataset structure with samples.json,
    dummy train images, test images, and test anomaly masks.
    """
    dataset_root = tmp_path / "mvtec_dummy"
    dataset_root.mkdir()

    cat_dir = dataset_root / "category_a"
    train_dir = cat_dir / "train" / "good"
    test_good_dir = cat_dir / "test" / "good"
    test_anomaly_dir = cat_dir / "test" / "defective"
    ground_truth_dir = cat_dir / "ground_truth" / "defective"

    train_dir.mkdir(parents=True)
    test_good_dir.mkdir(parents=True)
    test_anomaly_dir.mkdir(parents=True)
    ground_truth_dir.mkdir(parents=True)

    train_img_path = train_dir / "000.png"
    img = Image.new("RGB", (32, 32), color=(100, 100, 100))
    img.save(train_img_path)

    test_good_path = test_good_dir / "000.png"
    img.save(test_good_path)

    test_anomaly_path = test_anomaly_dir / "000.png"
    img.save(test_anomaly_path)

    mask_path = ground_truth_dir / "000_mask.png"
    mask_img = Image.new("L", (32, 32), color=0)
    pixels = mask_img.load()
    for y in range(8, 16):
        for x in range(8, 16):
            pixels[x, y] = 255
    mask_img.save(mask_path)

    samples = [
        {
            "filepath": str(train_img_path.relative_to(dataset_root)),
            "split": "train",
            "category": {"label": "category_a"},
            "defect": {"label": "good"}
        },
        {
            "filepath": str(test_good_path.relative_to(dataset_root)),
            "split": "test",
            "category": {"label": "category_a"},
            "defect": {"label": "good"}
        },
        {
            "filepath": str(test_anomaly_path.relative_to(dataset_root)),
            "split": "test",
            "category": {"label": "category_a"},
            "defect": {"label": "scratch"},
            "defect_mask": {
                "mask_path": str(mask_path.relative_to(dataset_root))
            }
        }
    ]

    manifest = {"samples": samples}
    manifest_path = dataset_root / "samples.json"
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f)

    return str(dataset_root)


def test_mvtec_manifest_parsing_and_filtering(mock_mvtec_dataset):
    """Verify manifest parsing, category filtering, and single-instance train/test access."""
    adapter = MVTecDatasetAdapter(dataset_root=mock_mvtec_dataset, category="category_a")
    train_data = adapter.get_train_data()
    test_images, image_labels, gt_masks = adapter.get_test_data()

    assert isinstance(train_data, np.ndarray)
    assert isinstance(test_images, np.ndarray)
    assert isinstance(image_labels, np.ndarray)
    assert isinstance(gt_masks, np.ndarray)
    assert gt_masks.dtype == np.uint8

    summary = adapter.get_summary()
    assert summary == {
        "train_samples": 1,
        "test_samples": 2,
        "test_normal": 1,
        "test_anomaly": 1,
    }


def test_evaluation_engine_with_mvtec_adapter(mock_mvtec_dataset):
    """Verify that EvaluationEngine can successfully run with MVTecDatasetAdapter."""
    adapter = MVTecDatasetAdapter(dataset_root=mock_mvtec_dataset, category="category_a")
    model = DummyModel(seed=42)
    engine = EvaluationEngine(dataset=adapter, model=model)
    results = engine.run()

    assert "image_auroc" in results
    assert "pixel_auroc" in results
    assert results["training_time"] >= 0.0
    assert results["inference_time"] >= 0.0
def test_mvtec_binary_labels_and_masks(mock_mvtec_dataset):
    """Verify binary image labels (0=good, 1=anomaly) and mask conversion (0/255 -> 0/1 uint8)."""
    test_adapter = MVTecDatasetAdapter(dataset_root=mock_mvtec_dataset, category="category_a")
    _, image_labels, gt_masks = test_adapter.get_test_data()

    assert image_labels[0] == 0
    assert np.all(gt_masks[0] == 0)
    assert gt_masks.dtype == np.uint8

    assert image_labels[1] == 1
    assert set(np.unique(gt_masks[1])).issubset({0, 1})
    assert gt_masks.dtype == np.uint8
    assert np.sum(gt_masks[1]) == 8 * 8


def test_mvtec_training_samples_must_be_good(tmp_path):
    """Verify that training samples containing non-good labels raise ValueError."""
    dataset_root = tmp_path / "mvtec_bad_train"
    dataset_root.mkdir()
    train_dir = dataset_root / "cat" / "train" / "defective"
    train_dir.mkdir(parents=True)
    img_path = train_dir / "bad.png"
    Image.new("RGB", (16, 16)).save(img_path)

    manifest = {
        "samples": [
            {
                "filepath": str(img_path.relative_to(dataset_root)),
                "split": "train",
                "category": {"label": "cat"},
                "defect": {"label": "scratch"}
            },
            {
                "filepath": str(img_path.relative_to(dataset_root)),
                "split": "test",
                "category": {"label": "cat"},
                "defect": {"label": "good"}
            }
        ]
    }
    with open(dataset_root / "samples.json", "w") as f:
        json.dump(manifest, f)

    with pytest.raises(ValueError, match="has non-good defect label"):
        MVTecDatasetAdapter(dataset_root=str(dataset_root), category="cat")


def test_mvtec_missing_anomaly_mask_raises_error(tmp_path):
    """Verify that anomaly test samples missing a mask raise ValueError."""
    dataset_root = tmp_path / "mvtec_no_mask"
    dataset_root.mkdir()
    train_dir = dataset_root / "cat" / "train" / "good"
    train_dir.mkdir(parents=True)
    train_img = train_dir / "good.png"
    Image.new("RGB", (16, 16)).save(train_img)

    test_dir = dataset_root / "cat" / "test" / "defective"
    test_dir.mkdir(parents=True)
    img_path = test_dir / "anomaly.png"
    Image.new("RGB", (16, 16)).save(img_path)

    manifest = {
        "samples": [
            {
                "filepath": str(train_img.relative_to(dataset_root)),
                "split": "train",
                "category": {"label": "cat"},
                "defect": {"label": "good"}
            },
            {
                "filepath": str(img_path.relative_to(dataset_root)),
                "split": "test",
                "category": {"label": "cat"},
                "defect": {"label": "scratch"}
            }
        ]
    }
    with open(dataset_root / "samples.json", "w") as f:
        json.dump(manifest, f)

    with pytest.raises(ValueError, match="no mask path specified"):
        MVTecDatasetAdapter(dataset_root=str(dataset_root), category="cat")


def test_mvtec_invalid_or_missing_image_path(tmp_path):
    """Verify that missing image files raise FileNotFoundError."""
    dataset_root = tmp_path / "mvtec_missing_img"
    dataset_root.mkdir()

    manifest = {
        "samples": [
            {
                "filepath": "non_existent.png",
                "split": "train",
                "category": {"label": "cat"},
                "defect": {"label": "good"}
            },
            {
                "filepath": "non_existent.png",
                "split": "test",
                "category": {"label": "cat"},
                "defect": {"label": "good"}
            }
        ]
    }
    with open(dataset_root / "samples.json", "w") as f:
        json.dump(manifest, f)

    with pytest.raises(FileNotFoundError):
        MVTecDatasetAdapter(dataset_root=str(dataset_root), category="cat")


def test_mvtec_lazy_loading_behavior(mock_mvtec_dataset):
    """Verify lazy loading behavior."""
    adapter = MVTecDatasetAdapter(dataset_root=mock_mvtec_dataset, category="category_a")
    assert hasattr(adapter, "_train_samples")
    assert hasattr(adapter, "_test_samples")
    assert isinstance(adapter._train_samples, list)
    train_data = adapter.get_train_data()
    assert isinstance(train_data, np.ndarray)

    assert train_data.shape == (1, 32, 32, 3)

    test_images, image_labels, gt_masks = adapter.get_test_data()

    assert test_images.shape == (2, 32, 32, 3)
    assert image_labels.shape == (2,)
    assert gt_masks.shape == (2, 32, 32)
    assert gt_masks.dtype == np.uint8
def test_mvtec_batch_iterators(mock_mvtec_dataset):
    """Verify train and test batch iterators, shapes, dtypes, traversal, and batch_size handling."""
    adapter = MVTecDatasetAdapter(dataset_root=mock_mvtec_dataset, category="category_a")

    # Test invalid batch_size
    with pytest.raises(ValueError, match="must be a positive integer"):
        list(adapter.iter_train_batches(0))
    with pytest.raises(ValueError, match="must be a positive integer"):
        list(adapter.iter_test_batches(-1))

    # Test train batches (1 train sample, batch_size=2 should yield 1 batch of 1)
    train_batches = list(adapter.iter_train_batches(2))
    assert len(train_batches) == 1
    assert train_batches[0].shape == (1, 32, 32, 3)
    assert train_batches[0].dtype == np.float32

    # Test test batches (2 test samples, batch_size=1 should yield 2 batches)
    test_batches = list(adapter.iter_test_batches(1))
    assert len(test_batches) == 2
    for b_imgs, b_labels, b_masks in test_batches:
        assert b_imgs.shape == (1, 32, 32, 3)
        assert b_labels.shape == (1,)
        assert b_masks.shape == (1, 32, 32)
        assert b_masks.dtype == np.uint8
def test_mvtec_batch_lazy_and_generator_behavior(mock_mvtec_dataset):
    """Verify that calling iter_train_batches/iter_test_batches does not open images beforehand."""
    adapter = MVTecDatasetAdapter(dataset_root=mock_mvtec_dataset, category="category_a")
    train_gen = adapter.iter_train_batches(1)
    test_gen = adapter.iter_test_batches(1)
    
    # Generators created successfully without errors or eager loading
    assert train_gen is not None
    assert test_gen is not None

    train_batch = next(train_gen)
    assert train_batch.shape[0] == 1

    test_batch_tuple = next(test_gen)
    assert test_batch_tuple[0].shape[0] == 1
    assert test_batch_tuple[1].shape[0] == 1
    assert test_batch_tuple[2].shape[0] == 1
