import numpy as np
import pytest
from benchmark.models import BaseModel, DummyModel

def test_base_model_is_abstract():
    """Verify that BaseModel cannot be instantiated directly."""
    with pytest.raises(TypeError):
        BaseModel()

def test_dummy_model_fit():
    """Verify that DummyModel.fit runs successfully without errors."""
    model = DummyModel(seed=42)
    train_data = np.zeros((10, 32, 32, 3))
    # Should not raise any exception
    model.fit(train_data)

def test_dummy_model_predict_with_array():
    """Verify predict output shapes and types when input is a numpy array."""
    model = DummyModel(seed=42)
    batch_size = 5
    h, w = 64, 64
    test_images = np.zeros((batch_size, h, w, 3))

    results = model.predict(test_images)

    assert isinstance(results, dict)
    assert "image_scores" in results
    assert "anomaly_maps" in results

    image_scores = results["image_scores"]
    anomaly_maps = results["anomaly_maps"]

    assert isinstance(image_scores, np.ndarray)
    assert isinstance(anomaly_maps, np.ndarray)

    assert image_scores.shape == (batch_size,)
    assert anomaly_maps.shape == (batch_size, h, w)

    # Check value ranges [0, 1]
    assert np.all(image_scores >= 0.0) and np.all(image_scores <= 1.0)
    assert np.all(anomaly_maps >= 0.0) and np.all(anomaly_maps <= 1.0)

def test_dummy_model_predict_with_int():
    """Verify predict output shapes when input is an integer count."""
    model = DummyModel(seed=123)
    batch_size = 8

    results = model.predict(batch_size)

    assert "image_scores" in results
    assert "anomaly_maps" in results
    assert results["image_scores"].shape == (batch_size,)
def test_base_model_fit_batches_not_implemented():
    """Verify that BaseModel subclasses without explicit fit_batches raise NotImplementedError."""
    class IncompleteModel(BaseModel):
        def fit(self, train_data):
            pass
        def predict(self, test_data):
            pass

    model = IncompleteModel()
    with pytest.raises(NotImplementedError, match="does not implement batch training"):
        model.fit_batches([])

def test_dummy_model_fit_batches_generator():
    """Verify that DummyModel.fit_batches successfully consumes a generator lazily."""
    model = DummyModel(seed=42)
    
    def mock_generator():
        for i in range(3):
            yield np.zeros((2, 32, 32, 3))

    # Should execute without error and consume generator
    model.fit_batches(mock_generator())

def test_dummy_model_fit_batches_empty_generator():
    """Verify that DummyModel.fit_batches handles empty generators cleanly."""
    model = DummyModel(seed=42)
    
    def empty_generator():
        return
        yield

    model.fit_batches(empty_generator())
