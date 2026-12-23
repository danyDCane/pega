from abc import ABC, abstractmethod
import numpy as np
from typing import Dict, Any, Tuple

class BaseDatasetAdapter(ABC):
    """
    Abstract base class for dataset adapters in the benchmark pipeline.
    Ensures a standardized interface for loading training data (normal only)
    and test data (with image labels and pixel-level ground truth masks).
    """

    @abstractmethod
    def get_train_data(self) -> np.ndarray:
        """
        Load and return normal training images.

        Returns:
            np.ndarray: Training images of shape (N_train, H, W, C) or similar.
        """
        pass

    @abstractmethod
    def get_test_data(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Load and return test images, image-level labels, and pixel-level ground truth masks.

        Returns:
            Tuple containing:
                - test_images: np.ndarray of shape (N_test, H, W, C)
                - image_labels: np.ndarray of shape (N_test,) [0: normal, 1: anomaly]
                - gt_masks: np.ndarray of shape (N_test, H, W) [0: normal pixel, 1: anomaly pixel]
        """
        pass
