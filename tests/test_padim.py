import numpy as np
import pytest
import torch
from benchmark.models.padim import PaDiMAdapter

def test_padim_adapter_init_and_preprocess():
    """Verify PaDiMAdapter initialization and image preprocessing."""
    adapter = PaDiMAdapter(device="cpu", backbone="resnet18", layers=["layer1", "layer2", "layer3"], seed=42)
    assert adapter.backbone == "resnet18"
    assert adapter.layers == ["layer1", "layer2", "layer3"]
    assert adapter.seed == 42

    dummy_images = np.random.rand(4, 224, 224, 3).astype(np.float32)
    tensor = adapter._preprocess(dummy_images)
    assert isinstance(tensor, torch.Tensor)
    assert tensor.shape == (4, 3, 224, 224)
    assert tensor.device.type == "cpu"

def test_padim_adapter_fit_and_predict():
    """Verify PaDiMAdapter fit, fit_batches, and predict workflows and output shapes/types."""
    adapter = PaDiMAdapter(device="cpu", backbone="resnet18", seed=42)

    # Small training data: 8 images of 224x224x3
    train_images = np.random.rand(8, 224, 224, 3).astype(np.float32)
    adapter.fit(train_images)

    test_images = np.random.rand(4, 224, 224, 3).astype(np.float32)
    results = adapter.predict(test_images)

    assert isinstance(results, dict)
    assert "image_scores" in results
    assert "anomaly_maps" in results

    img_scores = results["image_scores"]
    anom_maps = results["anomaly_maps"]

    assert isinstance(img_scores, np.ndarray)
    assert isinstance(anom_maps, np.ndarray)
    assert img_scores.shape == (4,)
    assert anom_maps.shape == (4, 224, 224)
    assert img_scores.dtype == np.float32
    assert anom_maps.dtype == np.float32

def test_padim_adapter_fit_batches():
    """Verify PaDiMAdapter fit_batches works with generator input."""
    adapter = PaDiMAdapter(device="cpu", backbone="resnet18", seed=123)

    def train_generator():
        for _ in range(3):
            yield np.random.rand(2, 224, 224, 3).astype(np.float32)

    adapter.fit_batches(train_generator())
    test_images = np.random.rand(2, 224, 224, 3).astype(np.float32)
    results = adapter.predict(test_images)

    assert results["image_scores"].shape == (2,)
    assert results["anomaly_maps"].shape == (2, 224, 224)

def test_padim_seed_consistency():
    """Verify that models initialized with the same seed produce identical indices/results."""
    adapter1 = PaDiMAdapter(device="cpu", backbone="resnet18", seed=999)
    adapter2 = PaDiMAdapter(device="cpu", backbone="resnet18", seed=999)
    adapter3 = PaDiMAdapter(device="cpu", backbone="resnet18", seed=888)

    assert torch.equal(adapter1.model.idx, adapter2.model.idx)
    assert not torch.equal(adapter1.model.idx, adapter3.model.idx)

    train_data = np.random.rand(4, 224, 224, 3).astype(np.float32)
    test_data = np.random.rand(2, 224, 224, 3).astype(np.float32)

    adapter1.fit(train_data)
    adapter2.fit(train_data)

    res1 = adapter1.predict(test_data)
    res2 = adapter2.predict(test_data)

    np.testing.assert_allclose(res1["image_scores"], res2["image_scores"], rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(res1["anomaly_maps"], res2["anomaly_maps"], rtol=1e-5, atol=1e-5)

def test_padim_predict_before_fit_raises_error():
    """Verify calling predict() before fit() raises RuntimeError."""
    adapter = PaDiMAdapter(device="cpu", backbone="resnet18", seed=42)
    test_data = np.random.rand(2, 224, 224, 3).astype(np.float32)

    with pytest.raises(RuntimeError, match="PaDiM model has not been fitted yet"):
        adapter.predict(test_data)
