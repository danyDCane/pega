import time
import numpy as np
from typing import Dict, Any, Optional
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
    1. Loads normal training data via Dataset Adapter and fits the Model (batch or array fallback).
    2. Loads test data via Dataset Adapter (iterating test batches).
    3. Feeds ONLY test images into Model.predict() batch by batch (preventing data leakage).
    4. Accumulates predictions and computes global image-level and pixel-level evaluation metrics.
    5. Measures and records training time and inference time separately.
    """

    def __init__(self, dataset: BaseDatasetAdapter, model: BaseModel, batch_size: int = 32) -> None:
        self.dataset = dataset
        self.model = model
        self.batch_size = batch_size

    def run(self, return_predictions: bool = False) -> Dict[str, Any]:
        """
        Execute the full benchmark workflow.

        Args:
            return_predictions: If True, include predictions (images, labels, masks,
                                image_scores, anomaly_maps) taken from the same
                                inference pass used for metric computation.

        Returns:
            Dict containing metrics, timing, and optionally predictions.
        """
        # 1. Fit model and measure training time
        start_train = time.perf_counter()
        
        # Check if model implements fit_batches and dataset implements iter_train_batches
        has_fit_batches = self.model.fit_batches.__func__ is not BaseModel.fit_batches
        has_iter_train = True
        try:
            # Test if iter_train_batches is implemented (not raising NotImplementedError on call)
            # We call it or inspect if method is overridden
            has_iter_train = self.dataset.iter_train_batches.__func__ is not BaseDatasetAdapter.iter_train_batches
        except (AttributeError, NotImplementedError):
            has_iter_train = False

        if has_fit_batches and has_iter_train:
            train_batches = self.dataset.iter_train_batches(batch_size=self.batch_size)
            self.model.fit_batches(train_batches)
        else:
            # Fallback to array interface
            train_data = self.dataset.get_train_data()
            self.model.fit(train_data)
            del train_data

        end_train = time.perf_counter()
        training_time = float(end_train - start_train)

        # 2. Predict using test batches and measure inference time
        start_infer = time.perf_counter()
        
        all_image_scores = []
        all_anomaly_maps = []
        all_image_labels = []
        all_gt_masks = []
        all_images = [] if return_predictions else None

        has_iter_test = True
        try:
            has_iter_test = self.dataset.iter_test_batches.__func__ is not BaseDatasetAdapter.iter_test_batches
        except (AttributeError, NotImplementedError):
            has_iter_test = False

        test_batch_iter = None
        if has_iter_test:
            try:
                test_batch_iter = self.dataset.iter_test_batches(batch_size=self.batch_size)
            except NotImplementedError:
                test_batch_iter = None

        if test_batch_iter is not None:
            batch_count = 0
            for batch_images, batch_labels, batch_masks in test_batch_iter:
                # Skip empty batches (do not increment valid batch count)
                if batch_images is None or len(batch_images) == 0:
                    continue
                
                batch_count += 1
                
                # Basic batch output validation
                predictions = self.model.predict(batch_images)
                if not isinstance(predictions, dict):
                    raise TypeError(f"Model predict() must return a dictionary, got {type(predictions)}")
                if "image_scores" not in predictions:
                    raise KeyError("Model predictions dictionary missing required key 'image_scores'.")
                if "anomaly_maps" not in predictions:
                    raise KeyError("Model predictions dictionary missing required key 'anomaly_maps'.")

                img_scores = np.asarray(predictions["image_scores"], dtype=np.float32)
                anom_maps = np.asarray(predictions["anomaly_maps"], dtype=np.float32)

                batch_size_actual = len(batch_images)
                if len(img_scores) != batch_size_actual:
                    raise ValueError(
                        f"Number of image_scores ({len(img_scores)}) must match batch size ({batch_size_actual})."
                    )
                if len(anom_maps) != batch_size_actual:
                    raise ValueError(
                        f"First dimension of anomaly_maps ({len(anom_maps)}) must match batch size ({batch_size_actual})."
                    )
                
                # Validate spatial shape of anomaly maps matches gt masks
                expected_spatial = (batch_masks.shape[1], batch_masks.shape[2])
                actual_spatial = (anom_maps.shape[1], anom_maps.shape[2])
                if actual_spatial != expected_spatial:
                    raise ValueError(
                        f"Anomaly maps spatial shape {actual_spatial} does not match GT masks spatial shape {expected_spatial}."
                    )

                all_image_scores.append(img_scores)
                all_anomaly_maps.append(anom_maps)
                all_image_labels.append(np.asarray(batch_labels, dtype=np.int64))
                all_gt_masks.append(np.asarray(batch_masks, dtype=np.uint8))
                if return_predictions:
                    all_images.append(np.asarray(batch_images))

            if batch_count == 0:
                raise ValueError("Test Generator yielded zero valid non-empty samples (empty test set).")
        else:
            # Fallback for dataset adapters without iter_test_batches
            test_images, image_labels, gt_masks = self.dataset.get_test_data()
            if test_images is None or len(test_images) == 0:
                raise ValueError("Test dataset get_test_data() returned empty test set.")
            
            predictions = self.model.predict(test_images)
            if not isinstance(predictions, dict):
                raise TypeError(f"Model predict() must return a dictionary, got {type(predictions)}")
            if "image_scores" not in predictions or "anomaly_maps" not in predictions:
                raise KeyError("Model predictions missing 'image_scores' or 'anomaly_maps'.")

            img_scores = np.asarray(predictions["image_scores"])
            anom_maps = np.asarray(predictions["anomaly_maps"])
            n_samples = len(test_images)

            if len(img_scores) != n_samples or len(anom_maps) != n_samples:
                raise ValueError("Prediction outputs length must match test dataset size.")

            expected_spatial = (gt_masks.shape[1], gt_masks.shape[2])
            actual_spatial = (anom_maps.shape[1], anom_maps.shape[2])
            if actual_spatial != expected_spatial:
                raise ValueError(
                    f"Anomaly maps spatial shape {actual_spatial} does not match GT masks spatial shape {expected_spatial}."
                )

            all_image_scores.append(img_scores)
            all_anomaly_maps.append(anom_maps)
            all_image_labels.append(image_labels)
            all_gt_masks.append(gt_masks)
            if return_predictions:
                all_images.append(test_images)
            del test_images

        end_infer = time.perf_counter()
        inference_time = float(end_infer - start_infer)

        # 3. Concatenate all batch results into global arrays
        if len(all_image_scores) > 0:
            global_image_scores = np.concatenate(all_image_scores, axis=0)
            global_anomaly_maps = np.concatenate(all_anomaly_maps, axis=0)
            global_image_labels = np.concatenate(all_image_labels, axis=0)
            global_gt_masks = np.concatenate(all_gt_masks, axis=0)
            global_images = np.concatenate(all_images, axis=0) if (return_predictions and all_images is not None and len(all_images) > 0) else None
        else:
            global_image_scores = np.array([], dtype=float)
            global_anomaly_maps = np.array([], dtype=float)
            global_image_labels = np.array([], dtype=int)
            global_gt_masks = np.array([], dtype=int)
            global_images = np.array([], dtype=float) if return_predictions else None

        # Release intermediate lists
        del all_image_scores, all_anomaly_maps, all_image_labels, all_gt_masks
        if return_predictions and all_images is not None:
            del all_images

        # 4. Compute global evaluation metrics
        image_auroc = compute_image_auroc(global_image_labels, global_image_scores)
        image_ap = compute_image_ap(global_image_labels, global_image_scores)
        pixel_auroc = compute_pixel_auroc(global_gt_masks, global_anomaly_maps)
        pixel_ap = compute_pixel_ap(global_gt_masks, global_anomaly_maps)

        metrics_result = {
            "image_auroc": image_auroc,
            "image_ap": image_ap,
            "pixel_auroc": pixel_auroc,
            "pixel_ap": pixel_ap,
            "training_time": training_time,
            "inference_time": inference_time,
        }

        if return_predictions:
            metrics_result["predictions"] = {
                "images": global_images,
                "labels": global_image_labels,
                "masks": global_gt_masks,
                "image_scores": global_image_scores,
                "anomaly_maps": global_anomaly_maps,
            }

        # Release global arrays
        del global_image_labels, global_gt_masks, global_image_scores, global_anomaly_maps
        if global_images is not None:
            del global_images

        return metrics_result
