#!/usr/bin/env python
"""
scripts/visualize_anomalies.py

CLI script for generating 4-panel anomaly localization visualizations for MVTec-AD dataset test samples.
"""

import os
import sys
import argparse
import numpy as np
import torch
import re
from typing import Tuple, Optional

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../src")))

from benchmark.datasets.mvtec import MVTecDatasetAdapter
from benchmark.models.patchcore import PatchCoreAdapter
from benchmark.models.dummy import DummyModel
from benchmark.utils.anomaly_viz import select_visualization_samples, render_four_panel_visualization

_DEVICE_PATTERN = re.compile(r"^(cpu|cuda(?::(\d+))?)$")

def _validate_args(parsed_args: argparse.Namespace, parser: argparse.ArgumentParser) -> None:
    if parsed_args.batch_size <= 0:
        parser.error("--batch-size must be greater than 0.")
    if parsed_args.image_size[0] <= 0 or parsed_args.image_size[1] <= 0:
        parser.error("--image-size height and width must be greater than 0.")
    if parsed_args.num_neighbors <= 0:
        parser.error("--num-neighbors must be greater than 0.")
    if not (0.0 < parsed_args.sampling_ratio <= 1.0):
        parser.error("--sampling-ratio must satisfy 0.0 < ratio <= 1.0.")
    if parsed_args.num_samples <= 0:
        parser.error("--num-samples must be greater than 0.")

    device_normalized = parsed_args.device.strip().lower()
    if not _DEVICE_PATTERN.match(device_normalized):
        parser.error(
            f"--device must be 'cpu', 'cuda', or 'cuda:N' (non-negative integer N), got '{parsed_args.device}'."
        )
    parsed_args.device = device_normalized

def resolve_device(requested_device: str, model_name: str) -> Tuple[str, Optional[str]]:
    device_normalized = requested_device.strip().lower()
    match = _DEVICE_PATTERN.match(device_normalized)
    if not match:
        raise ValueError(
            f"Invalid device '{requested_device}'. Expected 'cpu', 'cuda', or 'cuda:N'."
        )

    gpu_name: Optional[str] = None
    if device_normalized != "cpu":
        if not torch.cuda.is_available():
            raise RuntimeError(
                f"Requested device '{device_normalized}', but CUDA is not available."
            )
        device_index = int(match.group(2)) if match.group(2) is not None else 0
        device_count = torch.cuda.device_count()
        if device_index >= device_count:
            raise ValueError(
                f"Requested CUDA device '{device_normalized}' is out of range "
                f"(available CUDA devices: {device_count})."
            )
        gpu_name = torch.cuda.get_device_name(device_index)

    if model_name == "dummy":
        if device_normalized != "cpu":
            print(
                f"Note: DummyModel executes on CPU via NumPy; "
                f"recording actual execution device as 'cpu' instead of '{device_normalized}'."
            )
        return "cpu", None

    return device_normalized, gpu_name

def parse_args(args=None):
    parser = argparse.ArgumentParser(description="Generate 4-panel anomaly localization visualizations.")
    parser.add_argument("--model", type=str, default="patchcore", choices=["patchcore", "dummy"], help="Model name.")
    parser.add_argument("--category", type=str, default="transistor", help="MVTec-AD category name.")
    parser.add_argument("--dataset-root", type=str, default=r"D:\datasets\mvtec-ad", help="Path to MVTec dataset root.")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu", help="Computing device.")
    parser.add_argument("--num-samples", type=int, default=8, help="Number of samples to visualize.")
    parser.add_argument("--output-dir", type=str, default="outputs/visualizations/anomalies", help="Output directory.")
    parser.add_argument("--backbone", type=str, default="resnet18", help="Backbone for PatchCore.")
    parser.add_argument("--sampling-ratio", type=float, default=0.1, help="Coreset sampling ratio.")
    parser.add_argument("--num-neighbors", type=int, default=9, help="Number of nearest neighbors.")
    parser.add_argument("--batch-size", type=int, default=32, help="Batch size for training and inference.")
    parser.add_argument("--image-size", type=int, nargs=2, default=[224, 224], help="Image size as height width.")
    parsed_args = parser.parse_args(args)
    _validate_args(parsed_args, parser)
    return parsed_args

def main(args=None):
    parsed_args = parse_args(args)
    device, gpu_name = resolve_device(parsed_args.device, parsed_args.model)
    img_size = tuple(parsed_args.image_size)

    print(f"[*] Initializing dataset adapter for category '{parsed_args.category}' (img_size={img_size})...")
    dataset = MVTecDatasetAdapter(
        dataset_root=parsed_args.dataset_root,
        category=parsed_args.category,
        img_size=img_size
    )

    summary = dataset.get_summary()
    if summary is not None:
        print(f"Train samples (normal only): {summary['train_samples']}")
        print(
            f"Test samples total: {summary['test_samples']} "
            f"(Normal: {summary['test_normal']}, Anomaly: {summary['test_anomaly']})"
        )

    print(f"[*] Initializing model '{parsed_args.model}' on device '{device}'...")
    if parsed_args.model == "patchcore":
        model = PatchCoreAdapter(
            device=device,
            backbone=parsed_args.backbone,
            layers=["layer2", "layer3"],
            pre_trained=True,
            num_neighbors=parsed_args.num_neighbors,
            sampling_ratio=parsed_args.sampling_ratio
        )
    elif parsed_args.model == "dummy":
        model = DummyModel(device=device)
    else:
        raise ValueError(f"Unsupported model: {parsed_args.model}")

    print("[*] Fitting model using batch iterator (avoiding full train array loading)...")
    train_batches = dataset.iter_train_batches(batch_size=parsed_args.batch_size)
    model.fit_batches(train_batches)

    print("[*] Running inference test batch by batch (avoiding full test array loading)...")
    all_images = []
    all_labels = []
    all_masks = []
    all_scores = []
    all_maps = []

    test_batch_iter = dataset.iter_test_batches(batch_size=parsed_args.batch_size)
    for batch_images, batch_labels, batch_masks in test_batch_iter:
        if batch_images is None or len(batch_images) == 0:
            continue
        predictions = model.predict(batch_images)
        img_scores = np.asarray(predictions["image_scores"], dtype=np.float32)
        anom_maps = np.asarray(predictions["anomaly_maps"], dtype=np.float32)

        all_images.append(batch_images)
        all_labels.append(batch_labels)
        all_masks.append(batch_masks)
        all_scores.append(img_scores)
        all_maps.append(anom_maps)

    test_images = np.concatenate(all_images, axis=0)
    image_labels = np.concatenate(all_labels, axis=0)
    gt_masks = np.concatenate(all_masks, axis=0)
    image_scores = np.concatenate(all_scores, axis=0)
    anomaly_maps = np.concatenate(all_maps, axis=0)
    del all_images, all_labels, all_masks, all_scores, all_maps

    print(f"[*] Selecting {parsed_args.num_samples} samples (normal & anomaly mix)...")
    selected_samples = select_visualization_samples(
        images=test_images,
        labels=image_labels,
        masks=gt_masks,
        scores=image_scores,
        num_samples=parsed_args.num_samples
    )

    os.makedirs(parsed_args.output_dir, exist_ok=True)
    print(f"[*] Rendering visualizations to '{parsed_args.output_dir}'...")

    global_min = anomaly_maps.min()
    global_max = anomaly_maps.max()

    for sample in selected_samples:
        idx = sample["sample_index"]
        score = sample["score"]
        label = sample["label"]
        image = sample["image"]
        mask = sample["mask"]
        anom_map = anomaly_maps[idx]

        filename = f"{parsed_args.model}_{parsed_args.category}_sample_{idx:03d}_{'anomaly' if label==1 else 'normal'}.png"
        output_path = os.path.join(parsed_args.output_dir, filename)

        render_four_panel_visualization(
            image=image,
            gt_mask=mask,
            anomaly_map=anom_map,
            score=score,
            label=label,
            sample_id=idx,
            category=parsed_args.category,
            output_path=output_path,
            global_min=global_min,
            global_max=global_max
        )
        print(f"    [+] Saved visualization: {output_path}")

    print("[*] Anomaly visualization generation complete successfully!")

if __name__ == "__main__":
    main()
