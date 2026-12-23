import time
import numpy as np
from typing import Dict, Any
from .models.base import BaseModel
from .datasets.base import BaseDatasetAdapter
from .metrics.eval_metrics import (
    compute_image_auroc,
    compute_image_ap,
    compute_pixel_auroc,
    compute_pixel_ap,
)

class EvaluationEngine:
    """
    EvaluationEngine coordinates the benchmark pipeline:
    1. Loads normal training data via Dataset Adapter and fits the Model.
    2. Loads test data (images, labels, ground truth masks) via Dataset Adapter.
    3. Feeds ONLY test images into Model.predict() (preventing data leakage).
    4. Computes image-level and pixel-level evaluation metrics.
    5. Measures and records training time and inference time separately.
    """

    def __init__(self, dataset: BaseDatasetAdapter, model: BaseModel) -> None:
        self.dataset = dataset
        self.model = model

    def run(self) -> Dict[str, Any]:
        """
        Execute the full benchmark workflow.

        Returns:
            Dict containing:
                - image_auroc: float
                - image_ap: float
                - pixel_auroc: float
                - pixel_ap: float
                - training_time: float (seconds)
                - inference_time: float (seconds)
        """
        # 1. Get training data (normal only)
        train_data = self.dataset.get_train_data()

        # 2. Fit model and measure training time (only fit duration)
        start_train = time.perf_counter()
        self.model.fit(train_data)
        end_train = time.perf_counter()
        training_time = float(end_train - start_train)

        # 3. Get test data (images, labels, gt_masks)
        test_images, image_labels, gt_masks = self.dataset.get_test_data()

        # 4. Predict using test images ONLY (no labels or masks passed)
        start_infer = time.perf_counter()
        predictions = self.model.predict(test_images)
        end_infer = time.perf_counter()
        inference_time = float(end_infer - start_infer)

        image_scores = predictions["image_scores"]
        anomaly_maps = predictions["anomaly_maps"]

        # 5. Compute evaluation metrics
        image_auroc = compute_image_auroc(image_labels, image_scores)
        image_ap = compute_image_ap(image_labels, image_scores)
        pixel_auroc = compute_pixel_auroc(gt_masks, anomaly_maps)
        pixel_ap = compute_pixel_ap(gt_masks, anomaly_maps)

        return {
            "image_auroc": image_auroc,
            "image_ap": image_ap,
            "pixel_auroc": pixel_auroc,
            "pixel_ap": pixel_ap,
            "training_time": training_time,
            "inference_time": inference_time,
        }
