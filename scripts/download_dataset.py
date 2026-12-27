#!/usr/bin/env python
"""
Download MVTec-AD dataset from Hugging Face Hub (Voxel51/mvtec-ad)
and verify its structure, manifest, sample count, categories, and file existence.
"""

import os
import sys
import json
import argparse
from pathlib import Path
from huggingface_hub import snapshot_download

# Module constants (can be monkeypatched in unit tests)
EXPECTED_TOTAL_SAMPLES = 5354
EXPECTED_NUM_CATEGORIES = 15
EXPECTED_CATEGORIES = [
    "bottle", "cable", "capsule", "carpet", "grid", "hazelnut", "leather",
    "metal_nut", "pill", "screw", "tile", "toothbrush", "transistor", "wood", "zipper"
]
REPO_ID = "Voxel51/mvtec-ad"
REPO_TYPE = "dataset"
REVISION = "30a183a3b96e3aef953f230784b123b719b09d97"
PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _resolve_manifest_path(output_dir: Path, relative_path: str) -> Path:
    """Resolve a manifest path below the dataset output directory."""
    return output_dir / relative_path


def verify_dataset(output_dir: Path) -> list[str]:
    """
    Verify the dataset structure at output_dir.
    Returns a list of error strings. If empty, verification passed.
    """
    errors = []
    samples_json_path = output_dir / "samples.json"

    if not samples_json_path.exists():
        return [f"Missing manifest file: {samples_json_path}"]

    try:
        with open(samples_json_path, "r", encoding="utf-8") as f:
            data = json.load(f)
    except Exception as e:
        return [f"Failed to parse {samples_json_path} as JSON: {e}"]

    if not isinstance(data, dict) or "samples" not in data:
        return [f"Invalid manifest structure in {samples_json_path}: missing 'samples' root key"]

    samples = data["samples"]
    total_samples = len(samples)
    if total_samples != EXPECTED_TOTAL_SAMPLES:
        errors.append(f"Expected {EXPECTED_TOTAL_SAMPLES} samples in manifest, found {total_samples}")

    categories_found = set()
    for idx, sample in enumerate(samples):
        if not isinstance(sample, dict):
            errors.append(f"Sample at index {idx} is not a dictionary")
            continue

        category = sample.get("category")
        if not isinstance(category, dict) or not isinstance(category.get("label"), str):
            errors.append(f"Sample at index {idx} has invalid 'category'; expected {{'label': <string>}}")
        else:
            categories_found.add(category["label"])

        split = sample.get("split")
        defect = sample.get("defect")
        defect_label = defect.get("label") if isinstance(defect, dict) else None
        if split == "test" and defect_label != "good":
            defect_mask = sample.get("defect_mask")
            if not isinstance(defect_mask, dict) or not isinstance(defect_mask.get("mask_path"), str) or not defect_mask["mask_path"]:
                errors.append(
                    f"Test sample at index {idx} with defect label {defect_label!r} "
                    "is missing 'defect_mask.mask_path'"
                )

        filepath_rel = sample.get("filepath")
        if not filepath_rel:
            errors.append(f"Sample at index {idx} missing 'filepath'")
        else:
            abs_filepath = _resolve_manifest_path(output_dir, filepath_rel)
            if not abs_filepath.exists():
                errors.append(f"Image file does not exist: {abs_filepath}")

        defect_mask = sample.get("defect_mask")
        if defect_mask and isinstance(defect_mask, dict):
            mask_path_rel = defect_mask.get("mask_path")
            if mask_path_rel:
                abs_maskpath = _resolve_manifest_path(output_dir, mask_path_rel)
                if not abs_maskpath.exists():
                    errors.append(f"Mask file does not exist: {abs_maskpath}")

    if len(categories_found) != EXPECTED_NUM_CATEGORIES:
        errors.append(f"Expected {EXPECTED_NUM_CATEGORIES} categories, found {len(categories_found)}: {sorted(categories_found)}")

    for expected_cat in EXPECTED_CATEGORIES:
        if expected_cat not in categories_found:
            errors.append(f"Expected category '{expected_cat}' not found in manifest samples")

    return errors


def main():
    parser = argparse.ArgumentParser(description="Download and verify MVTec-AD dataset from Hugging Face.")
    parser.add_argument(
        "--output-dir",
        type=str,
        default="data/mvtec-ad",
        help="Local directory to download/verify dataset (default: data/mvtec-ad)."
    )
    parser.add_argument(
        "--verify-only",
        action="store_true",
        help="Only verify the dataset without attempting download if missing/incomplete."
    )
    args = parser.parse_args()

    output_dir_arg = Path(args.output_dir)
    output_dir = output_dir_arg if output_dir_arg.is_absolute() else PROJECT_ROOT / output_dir_arg
    output_dir = output_dir.resolve()

    def print_errors(prefix: str, verification_errors: list[str]) -> None:
        print(prefix)
        for err in verification_errors[:10]:
            print(f"    - {err}")
        if len(verification_errors) > 10:
            print(f"    ... and {len(verification_errors) - 10} more error(s)")
        print(f"    Total errors: {len(verification_errors)}")

    print(f"[*] Checking dataset at: {output_dir}")
    errors = verify_dataset(output_dir)

    if not errors:
        print("[+] Dataset verification passed successfully!")
        if not args.verify_only:
            print("[+] Dataset already exists and is fully verified. Skipping download.")
        print(f"\nNext step command:\n  python scripts/run_batch_benchmark.py --dataset-root {args.output_dir}")
        sys.exit(0)

    print_errors("[-] Dataset verification failed with the following reason(s):", errors)

    if args.verify_only:
        print("[-] --verify-only specified; exiting with status code 1.")
        sys.exit(1)

    print(f"[*] Downloading MVTec-AD dataset from repo '{REPO_ID}' (revision '{REVISION}') to '{output_dir}'...")
    try:
        output_dir.mkdir(parents=True, exist_ok=True)
        snapshot_download(
            repo_id=REPO_ID,
            repo_type=REPO_TYPE,
            revision=REVISION,
            local_dir=str(output_dir)
        )
    except Exception as e:
        print(f"[-] Download failed: {e}")
        sys.exit(1)

    print("[*] Re-verifying downloaded dataset...")
    post_errors = verify_dataset(output_dir)
    if post_errors:
        print_errors("[-] Post-download verification failed:", post_errors)
        sys.exit(1)

    print("[+] Dataset download and verification passed successfully!")
    print(f"\nNext step command:\n  python scripts/run_batch_benchmark.py --dataset-root {args.output_dir}")
    sys.exit(0)


if __name__ == "__main__":
    main()
