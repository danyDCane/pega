import json
import csv
from pathlib import Path
from datetime import datetime, timezone
from typing import Dict, Any, Optional

def save_experiment_results(
    results: Dict[str, Any],
    model_name: str,
    dataset_name: str = "MVTec-AD",
    category: str = "unknown",
    device: str = "cpu",
    gpu_name: Optional[str] = None,
    config: Optional[Dict[str, Any]] = None,
    output_dir: str = "outputs/results",
    run_id: Optional[str] = None,
) -> Dict[str, str]:
    """
    Save evaluation results and metadata to structured JSON and CSV files.
    
    Args:
        results: Dictionary containing metrics and timing from EvaluationEngine.run()
                 (image_auroc, image_ap, pixel_auroc, pixel_ap, training_time, inference_time).
        model_name: Name of the anomaly detection model (e.g. "PatchCore", "DummyModel").
        dataset_name: Name of the dataset (default: "MVTec-AD").
        category: Dataset category (e.g. "transistor").
        device: Device used for evaluation ("cpu" or "cuda").
        gpu_name: Optional GPU name string.
        config: Optional dictionary of model and runtime configuration (backbone, layers, image_size, batch_size, etc.).
        output_dir: Target output directory for JSON and CSV files.
        
    Returns:
        Dict containing paths to the saved json_path and csv_path.
    """
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    import uuid
    if run_id is None:
        run_id = str(uuid.uuid4())

    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    timestamp = datetime.now(timezone.utc).isoformat()
    config_dict = config if config is not None else {}

    # Extract metrics and timing with safe fallback defaults
    metrics = {
        "image_auroc": float(results.get("image_auroc", 0.0)),
        "image_ap": float(results.get("image_ap", 0.0)),
        "pixel_auroc": float(results.get("pixel_auroc", 0.0)),
        "pixel_ap": float(results.get("pixel_ap", 0.0)),
    }
    timing = {
        "training_time": float(results.get("training_time", 0.0)),
        "inference_time": float(results.get("inference_time", 0.0)),
    }

    # Construct complete unified experiment record
    record = {
        "run_id": run_id,
        "timestamp": timestamp,
        "model": model_name,
        "dataset": dataset_name,
        "category": category,
        "device": device,
        "gpu": gpu_name,
        "config": config_dict,
        "metrics": metrics,
        "timing": timing,
    }

    # Helper for JSON serialization of NumPy types or tuples
    def _default_encoder(obj: Any) -> Any:
        import numpy as np
        if isinstance(obj, (np.integer, np.floating)):
            return obj.item()
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        if isinstance(obj, tuple):
            return list(obj)
        raise TypeError(f"Object of type {type(obj)} is not JSON serializable")

    # 1. Save JSON (independent file per run using timestamp format)
    safe_timestamp = timestamp.replace(":", "-").replace(".", "-")
    json_filename = f"{model_name}_{category}_{run_id[:8]}_{safe_timestamp}.json"
    json_filepath = out_path / json_filename

    with open(json_filepath, "w", encoding="utf-8") as f:
        json.dump(record, f, indent=2, default=_default_encoder)

    # 2. Save/Append CSV (shared summary CSV file)
    csv_filepath = out_path / "benchmark_summary.csv"
    
    # Flatten record for CSV representation
    flat_record = {
        "run_id": run_id,
        "timestamp": timestamp,
        "model": model_name,
        "dataset": dataset_name,
        "category": category,
        "device": device,
        "gpu": gpu_name if gpu_name is not None else "",
        "backbone": config_dict.get("backbone", ""),
        "layers": str(config_dict.get("layers", "")) if config_dict.get("layers") is not None else "",
        "image_size": str(config_dict.get("image_size", "")) if config_dict.get("image_size") is not None else "",
        "batch_size": config_dict.get("batch_size", ""),
        "sampling_ratio": config_dict.get("sampling_ratio", ""),
        "num_neighbors": config_dict.get("num_neighbors", ""),
        "image_auroc": metrics["image_auroc"],
        "image_ap": metrics["image_ap"],
        "pixel_auroc": metrics["pixel_auroc"],
        "pixel_ap": metrics["pixel_ap"],
        "training_time": timing["training_time"],
        "inference_time": timing["inference_time"],
    }

    fieldnames = list(flat_record.keys())
    file_exists = csv_filepath.exists()

    existing_rows = []
    existing_fieldnames = []
    if file_exists:
        with open(csv_filepath, "r", encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f)
            if reader.fieldnames:
                existing_fieldnames = list(reader.fieldnames)
            for row in reader:
                existing_rows.append(row)

    if file_exists and "run_id" not in existing_fieldnames:
        bak_path = csv_filepath.with_suffix(csv_filepath.suffix + ".bak")
        import shutil
        shutil.copy2(csv_filepath, bak_path)

        all_fields = existing_fieldnames.copy()
        if "run_id" not in all_fields:
            all_fields.insert(0, "run_id")

        updated_rows = []
        for row in existing_rows:
            new_row = {field: "" for field in all_fields}
            for k, v in row.items():
                if k in new_row:
                    new_row[k] = v
            new_row["run_id"] = ""
            updated_rows.append(new_row)

        new_flat_record = {field: "" for field in all_fields}
        for k, v in flat_record.items():
            if k in new_flat_record:
                new_flat_record[k] = v
        updated_rows.append(new_flat_record)

        with open(csv_filepath, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=all_fields, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(updated_rows)
    else:
        with open(csv_filepath, "a", newline="", encoding="utf-8") as f:
            if not file_exists:
                writer = csv.DictWriter(f, fieldnames=fieldnames)
                writer.writeheader()
                writer.writerow(flat_record)
            else:
                writer = csv.DictWriter(f, fieldnames=existing_fieldnames, extrasaction="ignore")
                writer.writerow(flat_record)

    return {
        "json_path": str(json_filepath.resolve()),
        "csv_path": str(csv_filepath.resolve()),
    }
