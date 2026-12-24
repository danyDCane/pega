import numpy as np
from typing import Dict, Any
from .base import BaseModel

class DummyModel(BaseModel):
    """
    A dummy anomaly detection model for pipeline testing and benchmarking validation.
    Generates random or simple deterministic image scores and pixel-level anomaly maps.
    """

    def __init__(self, device: str = "cpu", seed: int = 42, **kwargs: Any) -> None:
        super().__init__(device=device, **kwargs)
        self.seed = seed
        self.rng = np.random.default_rng(seed)

    def fit(self, train_data: Any) -> None:
        """
        Dummy fit method that accepts normal training data.
        Does not perform actual training, but can record dataset properties if needed.
        """
        # For dummy model, training is a no-op
        pass
    def fit_batches(self, train_batches: Any) -> None:
        """
        Train DummyModel iteratively batch by batch from an iterable or generator.
        Consumes generator items lazily without loading the entire dataset into memory.
        """
        # Consume batches lazily to verify generator consumption without materializing full array
        for batch in train_batches:
            # For dummy model, fit is a no-op per batch, but we consume/iterate to test lazy evaluation
            pass

    def predict(self, test_data: Any) -> Dict[str, np.ndarray]:
        """
        Perform dummy inference on test data.

        Args:
            test_data: Iterable of images or numpy array of shape (N, H, W, C) or similar,
                       or an integer N specifying batch size, or a list/array of images.

        Returns:
            Dict containing:
                - 'image_scores': np.ndarray of shape (N,)
                - 'anomaly_maps': np.ndarray of shape (N, H, W)
        """
        # Determine batch size N and spatial dimensions H, W
        if isinstance(test_data, (list, np.ndarray)):
            test_array = np.asarray(test_data)
            if test_array.ndim >= 3:
                n_samples = test_array.shape[0]
                # Assuming input shape (N, H, W, C) or (N, C, H, W) or (N, H, W)
                # Let's inspect typical shapes
                if test_array.ndim == 4:
                    # Could be (N, H, W, C) or (N, C, H, W)
                    if test_array.shape[3] in [1, 3]:  # (N, H, W, C)
                        h, w = test_array.shape[1], test_array.shape[2]
                    else:  # (N, C, H, W)
                        h, w = test_array.shape[2], test_array.shape[3]
                elif test_array.ndim == 3:  # (N, H, W)
                    h, w = test_array.shape[1], test_array.shape[2]
                else:
                    h, w = 32, 32
            else:
                n_samples = len(test_data)
                h, w = 32, 32
        elif isinstance(test_data, int):
            n_samples = test_data
            h, w = 32, 32
        else:
            # Fallback for dataset/dataloader objects or other iterables
            try:
                n_samples = len(test_data)
            except (TypeError, AttributeError):
                n_samples = 4
            h, w = 32, 32

        # Generate random image-level scores between 0.0 and 1.0 as float32
        image_scores = self.rng.uniform(0.0, 1.0, size=(n_samples,)).astype(np.float32)

        # Generate random pixel-level anomaly maps of shape (N, H, W) between 0.0 and 1.0 as float32
        anomaly_maps = self.rng.uniform(0.0, 1.0, size=(n_samples, h, w)).astype(np.float32)

        return {
            "image_scores": image_scores,
            "anomaly_maps": anomaly_maps,
        }
