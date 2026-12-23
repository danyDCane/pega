import numpy as np
import pytest
from benchmark.datasets import BaseDatasetAdapter, DummyDatasetAdapter
from benchmark.models import DummyModel

def test_base_dataset_adapter_is_abstract():
    """Verify that BaseDatasetAdapter cannot be instantiated directly."""
    with pytest.raises(TypeError):
        BaseDatasetAdapter()

def test_dummy_dataset_adapter_shapes_and_types():
    """Verify DummyDatasetAdapter train and test data shapes, types, and counts."""
    adapter = DummyDatasetAdapter(seed=42, img_size=64)

    # 1. Train data verification
    train_data = adapter.get_train_data()
    assert isinstance(train_data, np.ndarray)
    assert train_data.shape == (20, 64, 64, 3)
    assert np.all(train_data >= 0.0) and np.all(train_data <= 1.0)

    # 2. Test data verification
    test_images, image_labels, gt_masks = adapter.get_test_data()
    
    assert isinstance(test_images, np.ndarray)
    assert isinstance(image_labels, np.ndarray)
    assert isinstance(gt_masks, np.ndarray)

    assert test_images.shape == (10, 64, 64, 3)
    assert image_labels.shape == (10,)
    assert gt_masks.shape == (10, 64, 64)

    # 3. Label and mask value checks
    # First 5 should be normal (label 0, empty mask)
    for i in range(5):
        assert image_labels[i] == 0
        assert np.all(gt_masks[i] == 0)

    # Last 5 should be anomaly (label 1, non-empty mask)
    for i in range(5, 10):
        assert image_labels[i] == 1
        assert np.sum(gt_masks[i]) > 0

def test_dataset_model_integration_without_leakage():
    """
    Verify that dataset adapter outputs can be correctly passed to DummyModel,
    and that ground truth labels / masks are strictly excluded from model inputs.
    """
    adapter = DummyDatasetAdapter(seed=42)
    model = DummyModel(seed=42)

    train_data = adapter.get_train_data()
    test_images, image_labels, gt_masks = adapter.get_test_data()

    # Fit model with normal training data only (no labels needed)
    model.fit(train_data)

    # Predict with test images only (NO image_labels or gt_masks passed to model)
    predictions = model.predict(test_images)

    assert "image_scores" in predictions
    assert "anomaly_maps" in predictions

    assert predictions["image_scores"].shape == (10,)
    assert predictions["anomaly_maps"].shape == (10, 64, 64)
