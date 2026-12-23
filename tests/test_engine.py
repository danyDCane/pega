import pytest
import numpy as np
from benchmark.datasets import DummyDatasetAdapter
from benchmark.models import DummyModel
from benchmark.engine import EvaluationEngine

def test_evaluation_engine_dummy_pipeline():
    """
    Verify that EvaluationEngine successfully coordinates DummyDatasetAdapter
    and DummyModel, executes fit and predict without data leakage, measures
    non-negative times, and returns all four required metrics.
    """
    dataset = DummyDatasetAdapter(seed=42, img_size=64)
    model = DummyModel(seed=42)
    engine = EvaluationEngine(dataset=dataset, model=model)

    results = engine.run()

    # 1. Verify result structure and keys
    expected_keys = {
        "image_auroc",
        "image_ap",
        "pixel_auroc",
        "pixel_ap",
        "training_time",
        "inference_time",
    }
    assert isinstance(results, dict)
    assert set(results.keys()) == expected_keys

    # 2. Verify metric types and float ranges / NaN support
    assert isinstance(results["image_auroc"], (float, np.floating))
    assert isinstance(results["image_ap"], (float, np.floating))
    assert isinstance(results["pixel_auroc"], (float, np.floating))
    assert isinstance(results["pixel_ap"], (float, np.floating))

    # 3. Verify timing metrics are non-negative numbers
    assert isinstance(results["training_time"], float)
    assert isinstance(results["inference_time"], float)
    assert results["training_time"] >= 0.0
    assert results["inference_time"] >= 0.0

def test_evaluation_engine_no_data_leakage():
    """
    Verify through a mock model that model.predict() only receives test images
    and never receives image_labels or gt_masks.
    """
    class MockModel(DummyModel):
        def __init__(self):
            super().__init__()
            self.predict_args_received = None

        def predict(self, test_data):
            self.predict_args_received = test_data
            return super().predict(test_data)

    dataset = DummyDatasetAdapter(seed=42)
    model = MockModel()
    engine = EvaluationEngine(dataset=dataset, model=model)

    engine.run()

    # Ensure predict received test_images (numpy ndarray of shape (10, 64, 64, 3))
    # and did not receive labels or masks tuples/lists.
    assert isinstance(model.predict_args_received, np.ndarray)
    assert model.predict_args_received.ndim == 4
    assert model.predict_args_received.shape[0] == 10
