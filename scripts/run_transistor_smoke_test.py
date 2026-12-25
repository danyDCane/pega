import time
import torch
import numpy as np
from benchmark.datasets.mvtec import MVTecDatasetAdapter
from benchmark.models.patchcore import PatchCoreAdapter
from benchmark.engine import EvaluationEngine
from benchmark.utils.exporter import save_experiment_results

def run_transistor_smoke_test():
    dataset_root = r"D:\datasets\mvtec-ad"
    category = "transistor"
    img_size = (224, 224)
    batch_size = 32
    device = "cuda" if torch.cuda.is_available() else "cpu"
    gpu_name = torch.cuda.get_device_name(0) if device == "cuda" else None

    print("==================================================")
    print("Stage 6A-3: PatchCore Transistor Smoke Test")
    print("==================================================")
    print(f"Device: {device}")
    if device == "cuda":
        print(f"GPU Name: {gpu_name}")

    # 1. Initialize dataset adapter
    print(f"Initializing MVTecDatasetAdapter for category '{category}'...")
    dataset = MVTecDatasetAdapter(dataset_root=dataset_root, category=category, img_size=img_size)

    n_train = len(dataset._train_samples)
    n_test = len(dataset._test_samples)
    
    # Count normal vs anomaly in test split
    n_test_normal = sum(1 for s in dataset._test_samples if s["defect_label"] == "good")
    n_test_anomaly = sum(1 for s in dataset._test_samples if s["defect_label"] != "good")

    print(f"Train samples (normal only): {n_train}")
    print(f"Test samples total: {n_test} (Normal: {n_test_normal}, Anomaly: {n_test_anomaly})")

    # 2. Initialize PatchCore model adapter
    print("Initializing PatchCoreAdapter (backbone=resnet18, layers=['layer2', 'layer3'])...")
    model = PatchCoreAdapter(
        device=device,
        backbone="resnet18",
        layers=["layer2", "layer3"],
        pre_trained=True,
        num_neighbors=9,
        sampling_ratio=0.1
    )

    # 3. Initialize Evaluation Engine
    engine = EvaluationEngine(dataset=dataset, model=model, batch_size=batch_size)

    # 4. Run evaluation pipeline
    print("Running EvaluationEngine workflow...")
    results = engine.run()

    # 5. Save and export experiment results
    print("Exporting experiment results to JSON and CSV...")
    config = {
        "backbone": model.backbone,
        "layers": list(model.layers) if model.layers is not None else [],
        "image_size": img_size,
        "batch_size": batch_size,
        "sampling_ratio": model.sampling_ratio,
        "num_neighbors": model.num_neighbors,
    }
    saved_paths = save_experiment_results(
        results=results,
        model_name="PatchCore",
        dataset_name="MVTec-AD",
        category=category,
        device=device,
        gpu_name=gpu_name,
        config=config,
        output_dir="outputs/results",
    )
    print(f"Saved JSON result to: {saved_paths['json_path']}")
    print(f"Saved CSV summary to: {saved_paths['csv_path']}")

    # 6. Report results
    print("\n--------------------------------------------------")
    print("Transistor Smoke Test Results:")
    print(f"Image AUROC : {results['image_auroc']:.4f}")
    print(f"Image AP    : {results['image_ap']:.4f}")
    print(f"Pixel AUROC : {results['pixel_auroc']:.4f}")
    print(f"Pixel AP    : {results['pixel_ap']:.4f}")
    print(f"Training Time   : {results['training_time']:.2f} seconds")
    print(f"Inference Time  : {results['inference_time']:.2f} seconds")
    print(f"Memory Bank Size: {model.model.memory_bank.shape}")
    print(f"Backbone        : {model.backbone}")
    print(f"Layers          : {model.layers}")
    print(f"Image Size      : {img_size}")
    print(f"Batch Size      : {batch_size}")
    print(f"Device          : {device}")
    print("--------------------------------------------------")

if __name__ == "__main__":
    run_transistor_smoke_test()

