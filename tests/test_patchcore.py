import pytest
import numpy as np
import torch
from benchmark.models.patchcore import PatchCoreAdapter

def test_patchcore_adapter_init_and_preprocess():
    adapter = PatchCoreAdapter(device="cpu", backbone="resnet18", layers=["layer2"], sampling_ratio=0.5)
    assert adapter.backbone == "resnet18"
    assert adapter.layers == ["layer2"]
    assert adapter.sampling_ratio == 0.5

    # Test preprocessing with numpy array (N, H, W, C) in [0, 1]
    dummy_images = np.random.rand(4, 224, 224, 3).astype(np.float32)
    tensor = adapter._preprocess(dummy_images)
    assert tensor.shape == (4, 3, 224, 224)
    assert tensor.dtype == torch.float32
    assert tensor.device.type == "cpu"

def test_patchcore_adapter_fit_and_predict():
    adapter = PatchCoreAdapter(device="cpu", backbone="resnet18", layers=["layer2"], sampling_ratio=0.5)
    
    # Create small dummy training data (e.g. 8 images of 224x224x3)
    train_images = np.random.rand(8, 224, 224, 3).astype(np.float32)
    adapter.fit(train_images)

    # Check memory bank exists and is non-empty
    assert hasattr(adapter.model, "memory_bank")
    assert adapter.model.memory_bank.numel() > 0

    # Test predict on test images
    test_images = np.random.rand(4, 224, 224, 3).astype(np.float32)
    preds = adapter.predict(test_images)

    assert isinstance(preds, dict)
    assert "image_scores" in preds
    assert "anomaly_maps" in preds

    image_scores = preds["image_scores"]
    anomaly_maps = preds["anomaly_maps"]

    assert image_scores.shape == (4,)
    assert anomaly_maps.shape == (4, 224, 224)
    assert image_scores.dtype == np.float32
    assert anomaly_maps.dtype == np.float32
    assert not np.isnan(image_scores).any()
    assert not np.isnan(anomaly_maps).any()
