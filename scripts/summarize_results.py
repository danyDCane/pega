import csv
from pathlib import Path
from typing import List, Dict, Any, Optional

def load_summary_records(summary_csv_path: str = "outputs/results/benchmark_summary.csv") -> List[Dict[str, str]]:
    """
    Load all benchmark experiment records from CSV using standard library csv.
    
    Args:
        summary_csv_path: Path to benchmark_summary.csv
        
    Returns:
        List of dictionaries containing experiment records. Returns empty list if file doesn't exist.
    """
    csv_path = Path(summary_csv_path)
    if not csv_path.exists():
        return []

    records = []
    with open(csv_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            records.append(row)
    return records

def filter_records(
    records: List[Dict[str, str]],
    model: Optional[str] = None,
    category: Optional[str] = None,
) -> List[Dict[str, str]]:
    """
    Filter experiment records by model name and/or category.
    """
    filtered = []
    for r in records:
        if model is not None and r.get("model", "").lower() != model.lower():
            continue
        if category is not None and r.get("category", "").lower() != category.lower():
            continue
        filtered.append(r)
    return filtered

def print_summary_table(records: List[Dict[str, str]]) -> None:
    """
    Print a clean, easy-to-read console table of benchmark records using standard library.
    """
    if not records:
        print("No benchmark experiment records found in outputs/results/benchmark_summary.csv.")
        print("Please run an evaluation (e.g. scripts/run_transistor_smoke_test.py) first.")
        return

    # Count unique models
    unique_models = set(r.get("model") for r in records)
    if len(unique_models) == 1:
        print(f"\n[Notice] Summary contains records for only 1 model ('{list(unique_models)[0]}').")
        print("This is a single-model experiment summary; full model-to-model comparison will require multiple models.\n")
    else:
        print(f"\n[Summary] Comparing {len(unique_models)} models across {len(records)} experimental runs.\n")

    # Define columns to display
    headers = [
        "Timestamp", "Model", "Category", "Device",
        "Img AUROC", "Img AP", "Pix AUROC", "Pix AP",
        "Train(s)", "Infer(s)"
    ]

    # Format rows
    rows = []
    for r in records:
        try:
            img_auroc = f"{float(r.get('image_auroc', 0)):.4f}"
            img_ap = f"{float(r.get('image_ap', 0)):.4f}"
            pix_auroc = f"{float(r.get('pixel_auroc', 0)):.4f}"
            pix_ap = f"{float(r.get('pixel_ap', 0)):.4f}"
            train_t = f"{float(r.get('training_time', 0)):.2f}"
            infer_t = f"{float(r.get('inference_time', 0)):.2f}"
        except (ValueError, TypeError):
            img_auroc = r.get('image_auroc', '')
            img_ap = r.get('image_ap', '')
            pix_auroc = r.get('pixel_auroc', '')
            pix_ap = r.get('pixel_ap', '')
            train_t = r.get('training_time', '')
            infer_t = r.get('inference_time', '')

        timestamp_short = r.get('timestamp', '').replace('T', ' ')[:19]
        row = [
            timestamp_short,
            r.get('model', ''),
            r.get('category', ''),
            r.get('device', ''),
            img_auroc,
            img_ap,
            pix_auroc,
            pix_ap,
            train_t,
            infer_t,
        ]
        rows.append(row)

    # Compute column widths
    col_widths = [len(h) for h in headers]
    for row in rows:
        for i, val in enumerate(row):
            col_widths[i] = max(col_widths[i], len(str(val)))

    # Print table header
    header_line = " | ".join(f"{h:<{col_widths[i]}}" for i, h in enumerate(headers))
    separator_line = "-+-".join("-" * col_widths[i] for i in range(len(headers)))

    print(header_line)
    print(separator_line)
    for row in rows:
        row_line = " | ".join(f"{val:<{col_widths[i]}}" for i, val in enumerate(row))
        print(row_line)
    print()

def main() -> None:
    import argparse
    parser = argparse.ArgumentParser(description="Summarize MVTec-AD benchmark results from CSV.")
    parser.add_argument("--model", type=str, default=None, help="Filter by model name (e.g. PatchCore)")
    parser.add_argument("--category", type=str, default=None, help="Filter by category (e.g. transistor)")
    parser.add_argument("--csv", type=str, default="outputs/results/benchmark_summary.csv", help="Path to summary CSV")
    args = parser.parse_args()

    records = load_summary_records(args.csv)
    filtered = filter_records(records, model=args.model, category=args.category)
    print_summary_table(filtered)

if __name__ == "__main__":
    main()
