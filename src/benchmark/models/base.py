from abc import ABC, abstractmethod
import numpy as np
from typing import Dict, Any, Union

class BaseModel(ABC):
    """
    Abstract base class for all anomaly detection models in the benchmark pipeline.
    Designed to accommodate feature-embedding models like PatchCore and 
    distribution-based models like PaDiM.
    """

    def __init__(self, device: str = "cpu", **kwargs: Any) -> None:
        self.device = device
        self.kwargs = kwargs

    @abstractmethod
    def fit(self, train_data: Any) -> None:
        """
        Train or memory-bank build the anomaly detection model using normal training data.

        Args:
            train_data: Normal training images or data loader.
        """
        pass
    def fit_batches(self, train_batches: Any) -> None:
        """
        Optional method to train or build memory bank using batches of training data iteratively.
        Allows models to process large training sets batch-by-batch without loading all into RAM.

        Args:
            train_batches: An iterable or generator yielding training batches (e.g. numpy arrays).
        """
        raise NotImplementedError(
            f"{self.__class__.__name__} does not implement batch training (fit_batches)."
        )

    @abstractmethod
    def predict(self, test_data: Any) -> Dict[str, np.ndarray]:
        """
        Perform inference on test data to compute anomaly scores and maps.

        Args:
            test_data: Test images or batch data.

        Returns:
            A dictionary containing at least:
                - 'image_scores': np.ndarray of shape (N,) with image-level anomaly scores.
                - 'anomaly_maps': np.ndarray of shape (N, H, W) with pixel-level anomaly maps.
        """
        pass
