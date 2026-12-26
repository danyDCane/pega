import os
import sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../src")))
sys.path.insert(0, os.path.dirname(__file__))

# MVTec-AD Benchmark CLI Runner
import argparse
import re
import torch
import numpy as np
from typing import Dict, Any, Optional, Sequence, Tuple

from benchmark.datasets.mvtec import MVTecDatasetAdapter
from benchmark.models.patchcore import PatchCoreAdapter
from benchmark.models.padim import PaDiMAdapter
from benchmark.models.dummy import DummyModel
from benchmark.engine import EvaluationEngine
from benchmark.utils.exporter import save_experiment_results

_DEVICE_PATTERN = re.compile(r"^(cpu|cuda(?::(\d+))?)$")


def _validate_args(parsed_args: argparse.Namespace, parser: argparse.ArgumentParser) -> None:
    if parsed_args.batch_size <= 0:
        parser.error("--batch-size must be greater than 0.")
    if parsed_args.image_size[0] <= 0 or parsed_args.image_size[1] <= 0:
        parser.error("--image-size height and width must be greater than 0.")
    if getattr(parsed_args, "num_neighbors", None) is not None and parsed_args.num_neighbors <= 0:
        parser.error("--num-neighbors must be greater than 0.")
    if getattr(parsed_args, "sampling_ratio", None) is not None and not (0.0 < parsed_args.sampling_ratio <= 1.0):
        parser.error("--sampling-ratio must satisfy 0.0 < ratio <= 1.0.")
    if getattr(parsed_args, "seed", None) is not None and parsed_args.seed < 0:
        parser.error("--seed must be a non-negative integer.")
    if parsed_args.num_samples <= 0:
        parser.error("--num-samples must be greater than 0.")

    device_normalized = parsed_args.device.strip().lower()
    if not _DEVICE_PATTERN.match(device_normalized):
        parser.error(
            f"--device must be 'cpu', 'cuda', or 'cuda:N' (non-negative integer N), got '{parsed_args.device}'."
        )
    parsed_args.device = device_normalized


def resolve_device(requested_device: str, model_name: str) -> Tuple[str, Optional[str]]:
    """
    Validate requested device availability and return the actual execution device
    and GPU name (or None when running on CPU).
    """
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


def parse_args(args: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="MVTec-AD Benchmark CLI Runner")
    parser.add_argument(
        "--model",
        type=str,
        default="patchcore",
        choices=["patchcore", "padim", "dummy"],
        help="Anomaly detection model to evaluate ('patchcore', 'padim', or 'dummy')."
    )
    parser.add_argument(
        "--category",
        type=str,
        default="transistor",
        help="MVTec-AD category (e.g. transistor, bottle, etc.)."
    )
    parser.add_argument(
        "--dataset-root",
        type=str,
        default=r"D:\datasets\mvtec-ad",
        help="Root directory of MVTec-AD dataset."
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda" if torch.cuda.is_available() else "cpu",
        help="Device to run model on ('cpu', 'cuda', or 'cuda:N')."
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=32,
        help="Batch size for training and inference (must be > 0)."
    )
    parser.add_argument(
        "--image-size",
        type=int,
        nargs=2,
        default=[224, 224],
        help="Image size as height width (e.g. 224 224; both must be > 0)."
    )
    parser.add_argument(
        "--backbone",
        type=str,
        default="resnet18",
        help="Backbone network for PatchCore (e.g. resnet18, wide_resnet50_2)."
    )
    parser.add_argument(
        "--sampling-ratio",
        type=float,
        default=0.1,
        help="Coreset sampling ratio for PatchCore (0.0 < ratio <= 1.0)."
    )
    parser.add_argument(
        "--num-neighbors",
        type=int,
        default=9,
        help="Number of nearest neighbors for PatchCore scoring (must be > 0)."
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for PaDiM feature selection (must be integer)."
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="outputs/results",
        help="Directory to save experiment JSON and CSV results."
    )
    parser.add_argument(
        "--visualize",
        action="store_true",
        help="Generate anomaly localization heatmaps and summary charts after benchmark run."
    )
    parser.add_argument(
        "--num-samples",
        type=int,
        default=8,
        help="Number of test samples to visualize when --visualize is enabled (must be > 0)."
    )
    parser.add_argument(
        "--viz-output-dir",
        type=str,
        default="outputs/visualizations",
        help="Directory to save visualizations and charts."
    )
    parsed_args = parser.parse_args(args)
    _validate_args(parsed_args, parser)
    return parsed_args


def main(args: Optional[Sequence[str]] = None) -> Dict[str, Any]:
    parsed_args = parse_args(args)

    requested_device = parsed_args.device
    device, gpu_name = resolve_device(requested_device, parsed_args.model)
    img_size = tuple(parsed_args.image_size)

    print("==================================================")
    print("MVTec-AD Benchmark CLI Runner")
    print("==================================================")
    print(f"Model         : {parsed_args.model}")
    print(f"Category      : {parsed_args.category}")
    print(f"Dataset Root  : {parsed_args.dataset_root}")
    if requested_device != device:
        print(f"Requested Dev : {requested_device}")
    print(f"Device        : {device}")
    if gpu_name:
        print(f"GPU Name      : {gpu_name}")
    print(f"Batch Size    : {parsed_args.batch_size}")
    print(f"Image Size    : {img_size}")

    print(f"Initializing MVTecDatasetAdapter for category '{parsed_args.category}'...")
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

    if parsed_args.model == "patchcore":
        print(
            f"Initializing PatchCoreAdapter (backbone={parsed_args.backbone}, "
            f"sampling_ratio={parsed_args.sampling_ratio}, "
            f"num_neighbors={parsed_args.num_neighbors})..."
        )
        model = PatchCoreAdapter(
            device=device,
            backbone=parsed_args.backbone,
            layers=["layer2", "layer3"],
            pre_trained=True,
            num_neighbors=parsed_args.num_neighbors,
            sampling_ratio=parsed_args.sampling_ratio
        )
        model_display_name = "PatchCore"
        config = {
            "backbone": model.backbone,
            "layers": list(model.layers) if model.layers is not None else [],
            "image_size": img_size,
            "batch_size": parsed_args.batch_size,
            "sampling_ratio": model.sampling_ratio,
            "num_neighbors": model.num_neighbors,
        }
    elif parsed_args.model == "padim":
        print(
            f"Initializing PaDiMAdapter (backbone={parsed_args.backbone}, "
            f"seed={parsed_args.seed})..."
        )
        model = PaDiMAdapter(
            device=device,
            backbone=parsed_args.backbone,
            layers=["layer1", "layer2", "layer3"],
            pre_trained=True,
            seed=parsed_args.seed
        )
        model_display_name = "PaDiM"
        config = {
            "backbone": model.backbone,
            "layers": list(model.layers) if model.layers is not None else [],
            "image_size": img_size,
            "batch_size": parsed_args.batch_size,
            "seed": model.seed,
        }
    elif parsed_args.model == "dummy":
        print("Initializing DummyModel...")
        model = DummyModel(device=device)
        model_display_name = "DummyModel"
        config = {
            "image_size": img_size,
            "batch_size": parsed_args.batch_size,
        }
    else:
        raise ValueError(f"Unknown model type '{parsed_args.model}'. Expected 'patchcore', 'padim', or 'dummy'.")

    import uuid
    run_id = str(uuid.uuid4())

    engine = EvaluationEngine(dataset=dataset, model=model, batch_size=parsed_args.batch_size)

    print("Running EvaluationEngine workflow...")
    results = engine.run(return_predictions=parsed_args.visualize)

    print(f"Exporting experiment results to '{parsed_args.output_dir}' (run_id={run_id})...")
    saved_paths = save_experiment_results(
        results=results,
        model_name=model_display_name,
        dataset_name="MVTec-AD",
        category=parsed_args.category,
        device=device,
        gpu_name=gpu_name,
        config=config,
        output_dir=parsed_args.output_dir,
        run_id=run_id,
    )
    print(f"Saved JSON result to: {saved_paths['json_path']}")
    print(f"Saved CSV summary to: {saved_paths['csv_path']}")

    # Optional visualization integration if --visualize is requested
    if parsed_args.visualize:
        print("\n[*] Generating anomaly localization visualizations and charts...")
        preds = results.get("predictions")
        if preds is not None:
            test_images = preds["images"]
            image_labels = preds["labels"]
            gt_masks = preds["masks"]
            image_scores = preds["image_scores"]
            anomaly_maps = preds["anomaly_maps"]

            from benchmark.utils.anomaly_viz import select_visualization_samples, render_four_panel_visualization
            import os

            selected_samples = select_visualization_samples(
                images=test_images,
                labels=image_labels,
                masks=gt_masks,
                scores=image_scores,
                num_samples=parsed_args.num_samples
            )

            viz_out_dir = os.path.join(parsed_args.viz_output_dir, parsed_args.category, run_id[:8])
            os.makedirs(viz_out_dir, exist_ok=True)

            global_min = float(anomaly_maps.min())
            global_max = float(anomaly_maps.max())

            for sample in selected_samples:
                idx = sample["sample_index"]
                score = sample["score"]
                label = sample["label"]
                image = sample["image"]
                mask = sample["mask"]
                anom_map = anomaly_maps[idx]

                filename = f"{model_display_name}_{parsed_args.category}_sample_{idx:03d}_{'anomaly' if label==1 else 'normal'}.png"
                output_path = os.path.join(viz_out_dir, filename)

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
                print(f"    [+] Saved heatmap visualization: {output_path}")

            # Also generate metrics & runtime charts using visualize_results logic if csv exists
            from visualize_results import generate_visualizations
            csv_path = saved_paths["csv_path"]
            generate_visualizations(csv_path=csv_path, model=model_display_name, category=parsed_args.category, output_dir=parsed_args.viz_output_dir)
            print(f"    [+] Generated summary charts in '{parsed_args.viz_output_dir}'")

    print("\n--------------------------------------------------")
    print(f"{model_display_name} Benchmark Results ({parsed_args.category}):")
    print(f"Image AUROC : {results['image_auroc']:.4f}")
    print(f"Image AP    : {results['image_ap']:.4f}")
    print(f"Pixel AUROC : {results['pixel_auroc']:.4f}")
    print(f"Pixel AP    : {results['pixel_ap']:.4f}")
    print(f"Training Time   : {results['training_time']:.2f} seconds")
    print(f"Inference Time  : {results['inference_time']:.2f} seconds")
    print("--------------------------------------------------")

    return results


if __name__ == "__main__":
    main()
