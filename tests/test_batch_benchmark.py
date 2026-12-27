import pytest
import json
import csv
from pathlib import Path
import subprocess
import math
import os

from scripts.run_batch_benchmark import MODELS, CATEGORIES, find_latest_valid_json, aggregate_results, main

def test_combination_count(tmp_path, monkeypatch):
    called_cmds = []
    def mock_run(cmd, cwd=None):
        called_cmds.append(cmd)
        class Res:
            returncode = 0
        return Res()
    monkeypatch.setattr(subprocess, "run", mock_run)
    out_dir = tmp_path / "results"
    sum_dir = tmp_path / "summary"
    try:
        main([
            "--output-dir", str(out_dir),
            "--summary-dir", str(sum_dir)
        ])
    except SystemExit:
        pass
    assert len(called_cmds) == len(MODELS) * len(CATEGORIES)


def test_output_paths_passed(tmp_path, monkeypatch):
    called_cmds = []
    def mock_run(cmd, cwd=None):
        called_cmds.append(cmd)
        class Res:
            returncode = 0
        return Res()
    monkeypatch.setattr(subprocess, "run", mock_run)

    out_dir = tmp_path / "results"
    viz_dir = tmp_path / "viz"
    sum_dir = tmp_path / "summary"

    try:
        main([
            "--models", "patchcore",
            "--categories", "bottle",
            "--output-dir", str(out_dir),
            "--viz-output-dir", str(viz_dir),
            "--summary-dir", str(sum_dir)
        ])
    except SystemExit:
        pass

    assert len(called_cmds) == 1
    cmd = called_cmds[0]
    assert "--output-dir" in cmd
    assert "--viz-output-dir" in cmd
    assert str(out_dir) in cmd
def test_skip_existing_valid(tmp_path, monkeypatch):
    out_dir = tmp_path / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    
    record = {
        "run_id": "test-run-123",
        "timestamp": "2026-01-01T00:00:00Z",
        "model": "PatchCore",
        "category": "bottle",
        "metrics": {"image_auroc": 0.9, "image_ap": 0.9, "pixel_auroc": 0.9, "pixel_ap": 0.9},
        "timing": {"training_time": 10.0, "inference_time": 2.0}
    }
    jf = out_dir / "PatchCore_bottle_12345678_2026-01-01T00-00-00Z.json"
    with open(jf, "w", encoding="utf-8") as f:
        json.dump(record, f)

    called_cmds = []
    monkeypatch.setattr(subprocess, "run", lambda cmd, cwd=None: called_cmds.append(cmd) or type("Res", (), {"returncode": 0})())

    try:
        main([
            "--models", "patchcore",
            "--categories", "bottle",
            "--output-dir", str(out_dir),
            "--summary-dir", str(tmp_path / "summary")
        ])
    except SystemExit:
        pass

    assert len(called_cmds) == 0

def test_corrupted_json_rerun(tmp_path, monkeypatch):
    out_dir = tmp_path / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    
    jf = out_dir / "PatchCore_bottle_12345678_2026-01-01T00-00-00Z.json"
    with open(jf, "w", encoding="utf-8") as f:
        f.write("{ invalid json")

    called_cmds = []
    monkeypatch.setattr(subprocess, "run", lambda cmd, cwd=None: called_cmds.append(cmd) or type("Res", (), {"returncode": 0})())

    try:
        main([
            "--models", "patchcore",
            "--categories", "bottle",
            "--output-dir", str(out_dir),
            "--summary-dir", str(tmp_path / "summary")
        ])
    except SystemExit:
        pass

    assert len(called_cmds) == 1

def test_force_flag(tmp_path, monkeypatch):
    out_dir = tmp_path / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    
    record = {
        "run_id": "test-run-123",
        "timestamp": "2026-01-01T00:00:00Z",
        "model": "PatchCore",
        "category": "bottle",
        "metrics": {"image_auroc": 0.9, "image_ap": 0.9, "pixel_auroc": 0.9, "pixel_ap": 0.9},
        "timing": {"training_time": 10.0, "inference_time": 2.0}
    }
    jf = out_dir / "PatchCore_bottle_12345678_2026-01-01T00-00-00Z.json"
    with open(jf, "w", encoding="utf-8") as f:
        json.dump(record, f)

    called_cmds = []
    monkeypatch.setattr(subprocess, "run", lambda cmd, cwd=None: called_cmds.append(cmd) or type("Res", (), {"returncode": 0})())

    try:
        main([
            "--models", "patchcore",
            "--categories", "bottle",
            "--output-dir", str(out_dir),
            "--summary-dir", str(tmp_path / "summary"),
            "--force"
        ])
    except SystemExit:
        pass

    assert len(called_cmds) == 1

def test_failure_continues(tmp_path, monkeypatch):
    import scripts.run_batch_benchmark as rbb
    monkeypatch.setattr(rbb, "__file__", str(tmp_path / "scripts" / "run_batch_benchmark.py"))
    
    out_dir = tmp_path / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    failed_txt = out_dir / "failed.txt"
    if failed_txt.exists():
        failed_txt.unlink()

    run_count = [0]
    def mock_run(cmd, cwd=None):
        run_count[0] += 1
        class Res:
            returncode = 1 if run_count[0] == 1 else 0
        return Res()

    monkeypatch.setattr(subprocess, "run", mock_run)

    exit_code = 0
    try:
        main([
            "--models", "patchcore",
            "--categories", "bottle", "cable",
            "--output-dir", str(out_dir),
            "--summary-dir", str(tmp_path / "summary")
        ])
    except SystemExit as e:
        exit_code = e.code

    assert exit_code == 1
    assert run_count[0] == 2
    assert failed_txt.exists()
    failed_content = failed_txt.read_text(encoding="utf-8")
    assert "model=patchcore" in failed_content
    assert "returncode=1" in failed_content
    if failed_txt.exists():
        failed_txt.unlink()
def test_averages_and_summary(tmp_path):
    out_dir = tmp_path / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    sum_dir = tmp_path / "summary"

    for cat, score in [("bottle", 0.8), ("cable", 1.0)]:
        record = {
            "run_id": f"run-{cat}",
            "timestamp": "2026-01-01T00:00:00Z",
            "model": "PatchCore",
            "category": cat,
            "metrics": {"image_auroc": score, "image_ap": score, "pixel_auroc": score, "pixel_ap": score},
            "timing": {"training_time": 10.0, "inference_time": 2.0}
        }
        jf = out_dir / f"PatchCore_{cat}_12345678_2026-01-01T00-00-00Z.json"
        with open(jf, "w", encoding="utf-8") as f:
            json.dump(record, f)

    complete = aggregate_results(["patchcore"], ["bottle", "cable"], out_dir, sum_dir)
    assert complete is True

    summary_csv = sum_dir / "model_summary.csv"
    with open(summary_csv, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        rows = list(reader)
    
    row_pc = [r for r in rows if r["model"] == "patchcore"][0]
    assert float(row_pc["image_auroc"]) == 0.9
    assert float(row_pc["training_time"]) == 20.0

def test_latest_timestamp_selection(tmp_path):
    out_dir = tmp_path / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    sum_dir = tmp_path / "summary"

    # File 1 has older JSON timestamp ("2026-01-01") but NEWER file modification time (st_mtime)
    r1 = {
        "run_id": "old-run",
        "timestamp": "2026-01-01T00:00:00Z",
        "model": "PatchCore",
        "category": "bottle",
        "metrics": {"image_auroc": 0.5, "image_ap": 0.5, "pixel_auroc": 0.5, "pixel_ap": 0.5},
        "timing": {"training_time": 5.0, "inference_time": 1.0}
    }
    jf1 = out_dir / "PatchCore_bottle_11111111_2026-01-01T00-00-00Z.json"
    with open(jf1, "w", encoding="utf-8") as f:
        json.dump(r1, f)

    import time
    time.sleep(0.02)

    # File 2 has newer JSON timestamp ("2026-01-02") but OLDER file modification time (st_mtime)
    r2 = {
        "run_id": "new-run",
        "timestamp": "2026-01-02T00:00:00Z",
        "model": "PatchCore",
        "category": "bottle",
        "metrics": {"image_auroc": 0.95, "image_ap": 0.95, "pixel_auroc": 0.95, "pixel_ap": 0.95},
        "timing": {"training_time": 10.0, "inference_time": 2.0}
    }
    jf2 = out_dir / "PatchCore_bottle_22222222_2026-01-02T00-00-00Z.json"
    with open(jf2, "w", encoding="utf-8") as f:
        json.dump(r2, f)

    # Explicitly set jf1 st_mtime to be strictly after jf2 st_mtime to prove sorting uses JSON timestamp, not file mtime
    os.utime(jf2, (time.time() - 100, time.time() - 100))
    os.utime(jf1, (time.time(), time.time()))

    matrix_csv = sum_dir / "model_category_matrix.csv"
    aggregate_results(["patchcore"], ["bottle"], out_dir, sum_dir)

    with open(matrix_csv, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        rows = list(reader)

    assert len(rows) == 1
    assert rows[0]["run_id"] == "new-run"
    assert float(rows[0]["image_auroc"]) == 0.95


def test_force_failure_exit_code(tmp_path, monkeypatch):
    out_dir = tmp_path / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    record = {
        "run_id": "test-run-123",
        "timestamp": "2026-01-01T00:00:00Z",
        "model": "PatchCore",
        "category": "bottle",
        "metrics": {"image_auroc": 0.9, "image_ap": 0.9, "pixel_auroc": 0.9, "pixel_ap": 0.9},
        "timing": {"training_time": 10.0, "inference_time": 2.0}
    }
    jf = out_dir / "PatchCore_bottle_12345678_2026-01-01T00-00-00Z.json"
    with open(jf, "w", encoding="utf-8") as f:
        json.dump(record, f)

    monkeypatch.setattr(subprocess, "run", lambda cmd, cwd=None: type("Res", (), {"returncode": 1})())

    exit_code = 0
    try:
        main([
            "--models", "patchcore",
            "--categories", "bottle",
            "--output-dir", str(out_dir),
            "--summary-dir", str(tmp_path / "summary"),
            "--force"
        ])
    except SystemExit as e:
        exit_code = e.code

    assert exit_code == 1
    assert (out_dir / "failed.txt").exists()


def test_summary_only_no_subprocess(tmp_path, monkeypatch):
    called = []
    monkeypatch.setattr(subprocess, "run", lambda cmd, cwd=None: called.append(cmd) or type("Res", (), {"returncode": 0})())

    out_dir = tmp_path / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    record = {
        "run_id": "test-run-123",
        "timestamp": "2026-01-01T00:00:00Z",
        "model": "PatchCore",
        "category": "bottle",
        "metrics": {"image_auroc": 0.9, "image_ap": 0.9, "pixel_auroc": 0.9, "pixel_ap": 0.9},
        "timing": {"training_time": 10.0, "inference_time": 2.0}
    }
    with open(out_dir / "PatchCore_bottle_12345678_2026-01-01T00-00-00Z.json", "w", encoding="utf-8") as f:
        json.dump(record, f)

    exit_code = 0
    try:
        main([
            "--models", "patchcore",
            "--categories", "bottle",
            "--output-dir", str(out_dir),
            "--summary-dir", str(tmp_path / "summary"),
            "--summary-only"
        ])
    except SystemExit as e:
        exit_code = e.code

    assert len(called) == 0
    assert exit_code == 0


def test_nan_treated_as_missing(tmp_path):
    out_dir = tmp_path / "results"
    out_dir.mkdir(parents=True, exist_ok=True)

    record = {
        "run_id": "nan-run",
        "timestamp": "2026-01-01T00:00:00Z",
        "model": "PatchCore",
        "category": "bottle",
        "metrics": {"image_auroc": float("nan"), "image_ap": 0.9, "pixel_auroc": 0.9, "pixel_ap": 0.9},
        "timing": {"training_time": 10.0, "inference_time": 2.0}
    }
    jf = out_dir / "PatchCore_bottle_12345678_2026-01-01T00-00-00Z.json"
    with open(jf, "w", encoding="utf-8") as f:
        json.dump(record, f)

    jf_found, rec = find_latest_valid_json(out_dir, "PatchCore", "bottle")
    assert jf_found is None
    assert rec is None


def test_third_model_monkeypatch(tmp_path, monkeypatch):
    import scripts.run_batch_benchmark as rbb
    monkeypatch.setitem(rbb.MODELS, "dummy", "DummyModel")
    monkeypatch.setattr(rbb, "CATEGORIES", ["bottle"])

    out_dir = tmp_path / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    sum_dir = tmp_path / "summary"

    record = {
        "run_id": "dummy-run",
        "timestamp": "2026-01-01T00:00:00Z",
        "model": "DummyModel",
        "category": "bottle",
        "metrics": {"image_auroc": 0.85, "image_ap": 0.85, "pixel_auroc": 0.85, "pixel_ap": 0.85},
        "timing": {"training_time": 1.0, "inference_time": 0.5}
    }
    jf = out_dir / "DummyModel_bottle_12345678_2026-01-01T00-00-00Z.json"
    with open(jf, "w", encoding="utf-8") as f:
        json.dump(record, f)

    complete = aggregate_results(["patchcore", "dummy"], ["bottle"], out_dir, sum_dir)
    assert (sum_dir / "model_summary.csv").exists()
    assert (sum_dir / "model_comparison.png").exists()
