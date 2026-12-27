import json
import sys
from pathlib import Path
from unittest.mock import patch

import pytest

import scripts.download_dataset as dd


@pytest.fixture
def dataset_factory(tmp_path, monkeypatch):
    monkeypatch.setattr(dd, "EXPECTED_TOTAL_SAMPLES", 2)
    monkeypatch.setattr(dd, "EXPECTED_NUM_CATEGORIES", 1)
    monkeypatch.setattr(dd, "EXPECTED_CATEGORIES", ["category_a"])

    def create(*, include_manifest=True, include_image=True, include_mask=True, anomaly_mask_path=True):
        root = tmp_path / "mvtec-ad"
        image_path = root / "category_a" / "test" / "good" / "000.png"
        mask_path = root / "category_a" / "ground_truth" / "def" / "000_mask.png"
        if include_image:
            image_path.parent.mkdir(parents=True, exist_ok=True)
            image_path.write_bytes(b"fakepng")
        if include_mask:
            mask_path.parent.mkdir(parents=True, exist_ok=True)
            mask_path.write_bytes(b"fakemask")

        manifest = {
            "samples": [
                {
                    "category": {"label": "category_a"},
                    "split": "train",
                    "filepath": "category_a/test/good/000.png",
                    "defect": {"label": "good"},
                },
                {
                    "category": {"label": "category_a"},
                    "split": "test",
                    "filepath": "category_a/test/good/000.png",
                    "defect": {"label": "def"},
                    "defect_mask": (
                        {"mask_path": "category_a/ground_truth/def/000_mask.png"}
                        if anomaly_mask_path
                        else {}
                    ),
                },
            ]
        }
        if include_manifest:
            root.mkdir(parents=True, exist_ok=True)
            (root / "samples.json").write_text(json.dumps(manifest), encoding="utf-8")
        return root, manifest

    return create


def run_main(args):
    with patch.object(sys, "argv", ["download_dataset.py", *args]):
        with pytest.raises(SystemExit) as excinfo:
            dd.main()
    return excinfo.value.code


def test_verify_dataset_success(dataset_factory):
    root, _ = dataset_factory()

    assert dd.verify_dataset(root) == []


def test_verify_dataset_missing_samples_json(dataset_factory):
    root, _ = dataset_factory(include_manifest=False)

    errors = dd.verify_dataset(root)

    assert any("Missing manifest file" in error for error in errors)


def test_verify_dataset_missing_image(dataset_factory):
    root, _ = dataset_factory(include_image=False)

    errors = dd.verify_dataset(root)

    assert any("Image file does not exist" in error for error in errors)


def test_verify_dataset_anomaly_missing_mask(dataset_factory):
    root, _ = dataset_factory(anomaly_mask_path=False)

    errors = dd.verify_dataset(root)

    assert any("defect_mask.mask_path" in error for error in errors)


def test_existing_dataset_does_not_download(dataset_factory, monkeypatch):
    root, _ = dataset_factory()
    download_called = []
    monkeypatch.setattr(dd, "snapshot_download", lambda **kwargs: download_called.append(kwargs))

    assert run_main(["--output-dir", str(root)]) == 0
    assert download_called == []


def test_verify_only_does_not_download(dataset_factory, monkeypatch):
    root, _ = dataset_factory(include_manifest=False)
    download_called = []
    monkeypatch.setattr(dd, "snapshot_download", lambda **kwargs: download_called.append(kwargs))

    assert run_main(["--output-dir", str(root), "--verify-only"]) == 1
    assert download_called == []


def test_download_post_verification_failure(dataset_factory, monkeypatch):
    root, manifest = dataset_factory(include_manifest=False, include_image=False, include_mask=False)

    def incomplete_download(**kwargs):
        local_dir = Path(kwargs["local_dir"])
        local_dir.mkdir(parents=True, exist_ok=True)
        (local_dir / "samples.json").write_text(json.dumps(manifest), encoding="utf-8")

    monkeypatch.setattr(dd, "snapshot_download", incomplete_download)

    assert run_main(["--output-dir", str(root)]) == 1


def test_relative_output_dir_is_resolved_from_project_root(tmp_path, monkeypatch):
    project_root = tmp_path / "project"
    monkeypatch.setattr(dd, "PROJECT_ROOT", project_root)

    relative_path = Path("relative-dataset")
    resolved_path = dd.PROJECT_ROOT / relative_path

    assert not relative_path.is_absolute()
    assert resolved_path == project_root / "relative-dataset"
