import pytest
import numpy as np
from benchmark.datasets import DummyDatasetAdapter
from benchmark.models import BaseModel, DummyModel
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

def test_evaluation_engine_batch_pipeline():
    """
    Verify that EvaluationEngine successfully coordinates batch training and batch
    inference using iter_train_batches and iter_test_batches, and computes global metrics.
    """
    dataset = DummyDatasetAdapter(seed=42, img_size=32)
    model = DummyModel(seed=42)
    engine = EvaluationEngine(dataset=dataset, model=model)

    results = engine.run()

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
    assert isinstance(results["image_auroc"], (float, np.floating))
    assert results["training_time"] >= 0.0
    assert results["inference_time"] >= 0.0

def test_evaluation_engine_batch_vs_array_fallback():
    """
    Verify that models without fit_batches (or datasets without iterators)
    gracefully fallback to the array interface without failure.
    """
    class LegacyModel(BaseModel):
        def __init__(self):
            super().__init__()
            self.fit_called = False
            self.predict_called = False

        def fit(self, train_data):
            self.fit_called = True

        def predict(self, test_data):
            self.predict_called = True
            n = len(test_data)
            return {
                "image_scores": np.zeros(n),
                "anomaly_maps": np.zeros((n, 32, 32)),
            }

    dataset = DummyDatasetAdapter(seed=42, img_size=32)
    model = LegacyModel()
    engine = EvaluationEngine(dataset=dataset, model=model)

    results = engine.run()
    assert model.fit_called
    assert model.predict_called
    assert "image_auroc" in results

def test_evaluation_engine_batch_no_leakage_and_tracking():
    """
    Verify that model receives training batches and test batches iteratively,
    and labels/masks are never passed to predict.
    """
    class TrackingModel(DummyModel):
        def __init__(self):
            super().__init__()
            self.train_batches_received = 0
            self.test_batches_received = 0
            self.predict_args = []

        def fit_batches(self, train_batches):
            for batch in train_batches:
                self.train_batches_received += 1

        def predict(self, test_data):
            self.test_batches_received += 1
            self.predict_args.append(test_data)
            return super().predict(test_data)

    dataset = DummyDatasetAdapter(seed=42, img_size=32)
    model = TrackingModel()
    engine = EvaluationEngine(dataset=dataset, model=model, batch_size=3)

    engine.run()

    assert model.train_batches_received > 0
    assert model.test_batches_received > 0
    for arg in model.predict_args:
        assert isinstance(arg, np.ndarray)
        assert arg.ndim == 4  # (B, H, W, C)

def test_evaluation_engine_fit_batches_exceptions_not_intercepted():
    """
    Verify that real internal exceptions (AttributeError, NotImplementedError)
    raised inside fit_batches() are not intercepted and do not trigger Fallback.
    """
    class BadFitBatchesModel(DummyModel):
        def fit_batches(self, train_batches):
            raise AttributeError("Real internal AttributeError during fit_batches")

    dataset = DummyDatasetAdapter(seed=42, img_size=32)
    model = BadFitBatchesModel()
    engine = EvaluationEngine(dataset=dataset, model=model)

    with pytest.raises(AttributeError, match="Real internal AttributeError during fit_batches"):
        engine.run()

    class BadFitBatchesNotImplModel(DummyModel):
        def fit_batches(self, train_batches):
            raise NotImplementedError("Real internal NotImplementedError during fit_batches")

    model2 = BadFitBatchesNotImplModel()
    engine2 = EvaluationEngine(dataset=dataset, model=model2)

    with pytest.raises(NotImplementedError, match="Real internal NotImplementedError during fit_batches"):
        engine2.run()

def test_evaluation_engine_empty_test_generator():
    """
    Verify that when Test Generator yields zero samples, EvaluationEngine raises ValueError.
    """
    class EmptyTestDataset(DummyDatasetAdapter):
        def iter_test_batches(self, batch_size: int):
            return
            yield

    dataset = EmptyTestDataset(seed=42, img_size=32)
    model = DummyModel(seed=42)
    engine = EvaluationEngine(dataset=dataset, model=model)

    with pytest.raises(ValueError, match="Test Generator yielded zero valid non-empty samples"):
        engine.run()

def test_batch_iterator_tail_behavior():
    """
    Verify tail batch behavior for N=5, batch_size=2 should yield [2, 2, 1].
    """
    dataset = DummyDatasetAdapter(seed=42, img_size=32)
    
    # Let's override get_train_data to return exactly 5 samples
    dataset.get_train_data = lambda: np.zeros((5, 32, 32, 3), dtype=np.float32)

    batches = list(dataset.iter_train_batches(batch_size=2))
    assert len(batches) == 3
    assert batches[0].shape == (2, 32, 32, 3)
    assert batches[1].shape == (2, 32, 32, 3)
    assert batches[2].shape == (1, 32, 32, 3)

def test_batch_output_validation_errors():
    """
    Verify that EvaluationEngine validates batch outputs and raises clear errors on mismatch.
    """
    class BadOutputModel(DummyModel):
        def predict(self, test_data):
            n = len(test_data)
            # Return wrong image_scores length
            return {
                "image_scores": np.zeros(n + 1),
                "anomaly_maps": np.zeros((n, 32, 32)),
            }

    dataset = DummyDatasetAdapter(seed=42, img_size=32)
    model = BadOutputModel()
    engine = EvaluationEngine(dataset=dataset, model=model, batch_size=5)

    with pytest.raises(ValueError, match="Number of image_scores"):
        engine.run()

def test_dummy_and_model_dtype_alignment():
    """
    Verify that DummyDatasetAdapter and DummyModel outputs are strictly aligned:
    - Images: float32
    - Image Scores: float32
    - Anomaly Maps: float32
    - GT Masks: uint8
    """
    dataset = DummyDatasetAdapter(seed=42, img_size=32)
    model = DummyModel(seed=42)

    train_data = dataset.get_train_data()
    assert train_data.dtype == np.float32

    test_images, image_labels, gt_masks = dataset.get_test_data()
    assert test_images.dtype == np.float32
    assert image_labels.dtype == np.int64
    assert gt_masks.dtype == np.uint8

    preds = model.predict(test_images)
    assert preds["image_scores"].dtype == np.float32
    assert preds["anomaly_maps"].dtype == np.float32

    # Check batch generator dtypes as well
    for b_imgs, b_labels, b_masks in dataset.iter_test_batches(batch_size=2):
        assert b_imgs.dtype == np.float32
        assert b_labels.dtype == np.int64
        assert b_masks.dtype == np.uint8
        break

def test_global_metrics_vs_batch_averaged_metrics():
    """
    Deterministic multi-batch test to verify that global evaluation metrics are computed
    by concatenating all test batches into a single global test set, rather than averaging
    per-batch metrics.
    
    Design:
    - Total test samples: 4 (2 normal, 2 anomalous)
    - Batch size: 2 -> 2 batches
    - Batch 0 (normal): labels=[0, 0], scores=[0.1, 0.2], masks=zeros(2, 16, 16), anom_maps=zeros(2, 16, 16)
    - Batch 1 (anomalous): labels=[1, 1], scores=[0.9, 0.8], masks=ones(2, 16, 16), anom_maps=ones(2, 16, 16)
    
    If computed globally (concatenated):
    - global_labels = [0, 0, 1, 1]
    - global_scores = [0.1, 0.2, 0.9, 0.8] -> Perfect ordering, AUROC = 1.0, AP = 1.0.
    
    If computed per-batch and averaged:
    - Batch 0 has only normal samples (labels=[0, 0]). Single-class AUROC is NaN (or 0.5 depending on metric handler).
    - Averaging batch metrics yields NaN or 0.5, which is distinctly different from global AUROC = 1.0.
    """
    from benchmark.metrics.eval_metrics import compute_image_auroc, compute_image_ap, compute_pixel_auroc, compute_pixel_ap

    class DeterministicDataset(DummyDatasetAdapter):
        def iter_test_batches(self, batch_size: int):
            # Batch 0: 2 normal samples
            b0_imgs = np.zeros((2, 16, 16, 3), dtype=np.float32)
            b0_labels = np.array([0, 0], dtype=np.int64)
            b0_masks = np.zeros((2, 16, 16), dtype=np.uint8)
            yield b0_imgs, b0_labels, b0_masks

            # Batch 1: 2 anomalous samples
            b1_imgs = np.ones((2, 16, 16, 3), dtype=np.float32)
            b1_labels = np.array([1, 1], dtype=np.int64)
            b1_masks = np.ones((2, 16, 16), dtype=np.uint8)
            yield b1_imgs, b1_labels, b1_masks

    class DeterministicModel(DummyModel):
        def predict(self, test_data):
            n = len(test_data)
            # If batch contains normal (zeros), return low scores; if anomalous (ones), return high scores
            if np.mean(test_data) < 0.5:
                scores = np.array([0.1, 0.2][:n], dtype=np.float32)
                maps = np.zeros((n, 16, 16), dtype=np.float32)
            else:
                scores = np.array([0.9, 0.8][:n], dtype=np.float32)
                maps = np.ones((n, 16, 16), dtype=np.float32)
            return {
                "image_scores": scores,
                "anomaly_maps": maps,
            }

    dataset = DeterministicDataset(seed=42, img_size=16)
    model = DeterministicModel(seed=42)
    engine = EvaluationEngine(dataset=dataset, model=model, batch_size=2)

    results = engine.run()

    # Global AUROC and AP must be 1.0 because global ranking is perfect ([0.1, 0.2, 0.9, 0.8] vs [0, 0, 1, 1])
    assert results["image_auroc"] == 1.0
    assert results["image_ap"] == 1.0
    assert results["pixel_auroc"] == 1.0
    assert results["pixel_ap"] == 1.0

def test_evaluation_engine_only_empty_batches_raises_error():
    """
    Verify that when Test Generator yields only empty batches (or None),
    EvaluationEngine raises ValueError and does not create (0,) arrays.
    """
    class OnlyEmptyBatchesDataset(DummyDatasetAdapter):
        def iter_test_batches(self, batch_size: int):
            yield np.array([], dtype=np.float32), np.array([], dtype=np.int64), np.array([], dtype=np.uint8)
            yield None, None, None

    dataset = OnlyEmptyBatchesDataset(seed=42, img_size=32)
    model = DummyModel(seed=42)
    engine = EvaluationEngine(dataset=dataset, model=model)

    with pytest.raises(ValueError, match="Test Generator yielded zero valid non-empty samples"):
        engine.run()


