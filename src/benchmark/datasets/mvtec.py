import json
import os
from typing import Dict, Tuple, List, Optional
import numpy as np
from PIL import Image
from .base import BaseDatasetAdapter

class MVTecDatasetAdapter(BaseDatasetAdapter):
    """
    MVTec-AD Dataset Adapter with lazy-loading support.
    Reads samples from samples.json and resolves paths relative to dataset root.
    """

    def __init__(self, dataset_root: str, category: str, img_size: Optional[Tuple[int, int]] = None, split: Optional[str] = None) -> None:
        self.dataset_root = dataset_root
        self.category = category
        self.img_size = img_size

        self.samples_json_path = os.path.join(dataset_root, "samples.json")
        if not os.path.exists(self.samples_json_path):
            raise FileNotFoundError(f"samples.json not found at {self.samples_json_path}")

        with open(self.samples_json_path, "r", encoding="utf-8") as f:
            data = json.load(f)

        if "samples" not in data:
            raise ValueError("Manifest JSON root must contain 'samples' key.")

        self._raw_samples = data["samples"]
        self._train_samples, self._test_samples = self._parse_and_validate_samples()

    def _parse_and_validate_samples(self) -> Tuple[List[dict], List[dict]]:
        train_filtered = []
        test_filtered = []

        for s in self._raw_samples:
            cat_label = s.get("category", {}).get("label")
            s_split = s.get("split")

            if cat_label != self.category or s_split not in ("train", "test"):
                continue

            filepath = s.get("filepath")
            if not filepath:
                raise ValueError("Sample missing 'filepath'.")

            if not os.path.isabs(filepath):
                abs_filepath = os.path.join(self.dataset_root, filepath)
            else:
                abs_filepath = filepath

            if not os.path.exists(abs_filepath):
                raise FileNotFoundError(f"Image file does not exist: {abs_filepath}")

            defect_label = s.get("defect", {}).get("label", "good")

            mask_path = None
            if s_split == "train":
                if defect_label != "good":
                    raise ValueError(f"Training sample {abs_filepath} has non-good defect label '{defect_label}'.")
            elif s_split == "test":
                if defect_label != "good":
                    defect_mask = s.get("defect_mask")
                    if not defect_mask or not defect_mask.get("mask_path"):
                        raise ValueError(f"Anomaly test sample {abs_filepath} has no mask path specified.")
                    rel_mask_path = defect_mask["mask_path"]
                    if not os.path.isabs(rel_mask_path):
                        abs_mask_path = os.path.join(self.dataset_root, rel_mask_path)
                    else:
                        abs_mask_path = rel_mask_path

                    if not os.path.exists(abs_mask_path):
                        raise FileNotFoundError(f"Defect mask file does not exist: {abs_mask_path}")
                    mask_path = abs_mask_path

            sample_info = {
                "filepath": abs_filepath,
                "defect_label": defect_label,
                "mask_path": mask_path
            }

            if s_split == "train":
                train_filtered.append(sample_info)
            elif s_split == "test":
                test_filtered.append(sample_info)

        if len(train_filtered) == 0:
            raise ValueError(f"No train samples found for category '{self.category}'.")
        if len(test_filtered) == 0:
            raise ValueError(f"No test samples found for category '{self.category}'.")

        return train_filtered, test_filtered

    def get_summary(self) -> Dict[str, int]:
        """
        Return public sample count statistics for loaded train and test splits.
        """
        n_train = len(self._train_samples)
        n_test = len(self._test_samples)
        n_test_normal = sum(1 for s in self._test_samples if s["defect_label"] == "good")
        return {
            "train_samples": n_train,
            "test_samples": n_test,
            "test_normal": n_test_normal,
            "test_anomaly": n_test - n_test_normal,
        }

    def get_train_data(self) -> np.ndarray:
        """
        Lazy-load or load train images as np.ndarray.
        Returns array of shape (N_train, H, W, C) with values in [0.0, 1.0].
        """
        images = []
        for sample in self._train_samples:
            img = Image.open(sample["filepath"]).convert("RGB")
            if self.img_size is not None:
                img = img.resize((self.img_size[1], self.img_size[0]), Image.Resampling.BILINEAR)
            img_np = np.array(img, dtype=np.float32) / 255.0
            images.append(img_np)

        return np.array(images, dtype=np.float32)

    def get_test_data(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Load test images, image-level labels, and pixel-level ground truth masks.
        Returns:
            - test_images: np.ndarray of shape (N_test, H, W, C)
            - image_labels: np.ndarray of shape (N_test,) [0: good, 1: anomaly]
            - gt_masks: np.ndarray of shape (N_test, H, W) [0: normal pixel, 1: anomaly pixel] with dtype np.uint8
        """
        images = []
        labels = []
        masks = []

        for sample in self._test_samples:
            img = Image.open(sample["filepath"]).convert("RGB")
            if self.img_size is not None:
                img = img.resize((self.img_size[1], self.img_size[0]), Image.Resampling.BILINEAR)
            img_np = np.array(img, dtype=np.float32) / 255.0

            d_label = sample["defect_label"]
            bin_label = 0 if d_label == "good" else 1

            mask_path = sample["mask_path"]
            if mask_path is not None:
                mask_img = Image.open(mask_path).convert("L")
                if self.img_size is not None:
                    mask_img = mask_img.resize((self.img_size[1], self.img_size[0]), Image.Resampling.NEAREST)
                mask_np = np.array(mask_img, dtype=np.uint8)
                mask_bin = (mask_np > 127).astype(np.uint8)

                expected_shape = (img.height, img.width)
                if mask_bin.shape != expected_shape:
                    raise ValueError(f"Mask shape {mask_bin.shape} does not match image shape {expected_shape}")
            else:
                mask_bin = np.zeros((img.height, img.width), dtype=np.uint8)

            images.append(img_np)
            labels.append(bin_label)
            masks.append(mask_bin)

        return (
            np.array(images, dtype=np.float32),
            np.array(labels, dtype=np.int64),
            np.array(masks, dtype=np.uint8)
        )
    def iter_train_batches(self, batch_size: int):
        """
        Generator to yield training image batches of size batch_size.
        Validates batch_size is a positive integer.
        """
        if not isinstance(batch_size, int) or batch_size <= 0:
            raise ValueError(f"batch_size must be a positive integer, got {batch_size}")

        total_samples = len(self._train_samples)
        for i in range(0, total_samples, batch_size):
            batch_samples = self._train_samples[i : i + batch_size]
            images = []
            for sample in batch_samples:
                with Image.open(sample["filepath"]) as img:
                    img_rgb = img.convert("RGB")
                    if self.img_size is not None:
                        img_rgb = img_rgb.resize((self.img_size[1], self.img_size[0]), Image.Resampling.BILINEAR)
                    img_np = np.array(img_rgb, dtype=np.float32) / 255.0
                    images.append(img_np)
            yield np.array(images, dtype=np.float32)

    def iter_test_batches(self, batch_size: int):
        """
        Generator to yield test batches (images, labels, masks) of size batch_size.
        Validates batch_size is a positive integer.
        """
        if not isinstance(batch_size, int) or batch_size <= 0:
            raise ValueError(f"batch_size must be a positive integer, got {batch_size}")

        total_samples = len(self._test_samples)
        for i in range(0, total_samples, batch_size):
            batch_samples = self._test_samples[i : i + batch_size]
            images = []
            labels = []
            masks = []

            for sample in batch_samples:
                with Image.open(sample["filepath"]) as img:
                    img_rgb = img.convert("RGB")
                    if self.img_size is not None:
                        img_rgb = img_rgb.resize((self.img_size[1], self.img_size[0]), Image.Resampling.BILINEAR)
                    img_np = np.array(img_rgb, dtype=np.float32) / 255.0

                d_label = sample["defect_label"]
                bin_label = 0 if d_label == "good" else 1

                mask_path = sample["mask_path"]
                if mask_path is not None:
                    with Image.open(mask_path) as mask_img_file:
                        mask_img = mask_img_file.convert("L")
                        if self.img_size is not None:
                            mask_img = mask_img.resize((self.img_size[1], self.img_size[0]), Image.Resampling.NEAREST)
                        mask_np = np.array(mask_img, dtype=np.uint8)
                        mask_bin = (mask_np > 127).astype(np.uint8)

                        expected_shape = (img_rgb.height, img_rgb.width)
                        if mask_bin.shape != expected_shape:
                            raise ValueError(f"Mask shape {mask_bin.shape} does not match image shape {expected_shape}")
                else:
                    mask_bin = np.zeros((img_rgb.height, img_rgb.width), dtype=np.uint8)

                images.append(img_np)
                labels.append(bin_label)
                masks.append(mask_bin)

            yield (
                np.array(images, dtype=np.float32),
                np.array(labels, dtype=np.int64),
                np.array(masks, dtype=np.uint8)
            )
