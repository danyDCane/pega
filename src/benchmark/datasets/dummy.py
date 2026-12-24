import numpy as np
from typing import Tuple
from .base import BaseDatasetAdapter

class DummyDatasetAdapter(BaseDatasetAdapter):
    """
    Dummy dataset adapter that generates synthetic training and testing data
    conforming to the MVTec-AD data structure requirements.
    
    Specifications:
    - Train dataset: 20 normal images of shape (64, 64, 3).
    - Test dataset: 10 images (5 normal, 5 anomalous) of shape (64, 64, 3).
    - Anomalous test images contain a bright square patch.
    - Ground truth masks: binary array of shape (64, 64) [0 for normal, 1 for anomaly].
    - Image labels: 0 for normal, 1 for anomaly.
    """

    def __init__(self, seed: int = 42, img_size: int = 64) -> None:
        self.seed = seed
        self.img_size = img_size
        self.rng = np.random.default_rng(seed)

    def iter_train_batches(self, batch_size: int):
        """
        Iterate and yield training image batches.
        """
        if not isinstance(batch_size, int) or batch_size <= 0:
            raise ValueError(f"batch_size must be a positive integer, got {batch_size}")
        train_data = self.get_train_data()
        for i in range(0, len(train_data), batch_size):
            yield train_data[i : i + batch_size]

    def iter_test_batches(self, batch_size: int):
        """
        Iterate and yield test image batches, labels, and masks.
        """
        if not isinstance(batch_size, int) or batch_size <= 0:
            raise ValueError(f"batch_size must be a positive integer, got {batch_size}")
        test_images, image_labels, gt_masks = self.get_test_data()
        for i in range(0, len(test_images), batch_size):
            yield (
                test_images[i : i + batch_size],
                image_labels[i : i + batch_size],
                gt_masks[i : i + batch_size]
            )
    def get_train_data(self) -> np.ndarray:
        """
        Generate 20 normal training images.
        Returns:
            np.ndarray of shape (20, 64, 64, 3) with dtype float32.
        """
        n_train = 20
        train_images = self.rng.uniform(0.1, 0.4, size=(n_train, self.img_size, self.img_size, 3)).astype(np.float32)
        return train_images

    def get_test_data(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Generate 10 test images (5 normal, 5 anomalous), along with labels and ground truth masks.
        
        Returns:
            Tuple[test_images, image_labels, gt_masks]:
                - test_images: (10, 64, 64, 3)
                - image_labels: (10,) [0 or 1]
                - gt_masks: (10, 64, 64) [0 or 1]
        """
        n_normal = 5
        n_anomaly = 5
        n_test = n_normal + n_anomaly

        test_images = np.zeros((n_test, self.img_size, self.img_size, 3), dtype=np.float32)
        image_labels = np.zeros((n_test,), dtype=np.int64)
        gt_masks = np.zeros((n_test, self.img_size, self.img_size), dtype=np.int64)

        # 1. Generate normal test images (indices 0 to 4)
        for i in range(n_normal):
            test_images[i] = self.rng.uniform(0.1, 0.4, size=(self.img_size, self.img_size, 3)).astype(np.float32)
            image_labels[i] = 0
            gt_masks[i] = np.zeros((self.img_size, self.img_size), dtype=np.uint8)

        # 2. Generate anomalous test images (indices 5 to 9)
        patch_size = 16
        start_y, start_x = 24, 24

        for i in range(n_normal, n_test):
            # Base background
            img = self.rng.uniform(0.1, 0.4, size=(self.img_size, self.img_size, 3)).astype(np.float32)
            mask = np.zeros((self.img_size, self.img_size), dtype=np.uint8)

            # Insert bright square patch as anomaly
            img[start_y:start_y+patch_size, start_x:start_x+patch_size, :] = 0.9
            mask[start_y:start_y+patch_size, start_x:start_x+patch_size] = 1

            test_images[i] = img
            image_labels[i] = 1
            gt_masks[i] = mask

        return test_images.astype(np.float32), image_labels.astype(np.int64), gt_masks.astype(np.uint8)
