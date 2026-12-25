from abc import ABC, abstractmethod
import numpy as np
from typing import Dict, Any, Optional, Tuple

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
    def iter_train_batches(self, batch_size: int) -> Any:
        """
        Iterate and yield training image batches.

        Args:
            batch_size (int): Number of images per batch.

        Yields:
            np.ndarray: Training images batch of shape (B, H, W, C).
        """
        raise NotImplementedError(
            f"{self.__class__.__name__} does not implement training batch iteration (iter_train_batches)."
        )

    def get_summary(self) -> Optional[Dict[str, Any]]:
        """
        Optional method returning public dataset sample count statistics.

        Returns:
            Optional dict with keys such as 'train_samples', 'test_samples',
            'test_normal', and 'test_anomaly', or None if unsupported.
        """
        return None

    def iter_test_batches(self, batch_size: int) -> Any:
        """
        Iterate and yield test image batches along with labels and masks.

        Args:
            batch_size (int): Number of samples per batch.

        Yields:
            Tuple containing:
                - batch_images: np.ndarray of shape (B, H, W, C)
                - batch_labels: np.ndarray of shape (B,)
                - batch_masks: np.ndarray of shape (B, H, W)
        """
        raise NotImplementedError(
            f"{self.__class__.__name__} does not implement test batch iteration (iter_test_batches)."
        )
