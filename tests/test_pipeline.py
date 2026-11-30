"""End-to-end smoke tests of the pipeline and the command line."""

import json

import matplotlib.pyplot as plt
import pytest

from engagement.__main__ import main
from engagement.config import (
    DEFAULT_DATA_PATH,
    FAST_SCALING_SIZES,
    MODEL_NAMES,
    RESULT_KEYS,
)
from engagement.pipeline import run_pipeline

FIGURES = [
    "ablation", "category_content_heatmap", "class_distribution", "confusion_matrices",
    "engagement_by_content_type", "engagement_by_hour", "feature_importance",
    "fit_predict_times", "followers_vs_rate", "missing_values", "model_comparison",
    "model_sizes", "scaling_fit_time", "scaling_model_size", "scaling_predict_time",
]
TABLES = [
    "ablation", "classification_reports", "cleaning_summary", "complexity_measurements",
    "complexity_theory", "cv_results_summary", "demo_predictions", "feature_importance",
    "scaling_exponents", "scaling_results", "test_metrics",
]


@pytest.fixture(scope="module")
def run(tmp_path_factory):
    root = tmp_path_factory.mktemp("run")
    report = run_pipeline(root / "outputs", root / "data", fast=True)
    return root, report


def _stems(directory):
    return sorted(path.stem for path in directory.iterdir())


def test_all_outputs_are_written(run):
    root, _ = run
    assert (root / "data" / DEFAULT_DATA_PATH.name).is_file()
    assert _stems(root / "outputs" / "figures") == FIGURES
    assert _stems(root / "outputs" / "tables") == TABLES
    assert not plt.get_fignums()


def test_results_file_matches_the_returned_results(run):
    root, report = run
    saved = json.loads((root / "outputs" / "results.json").read_text(encoding="utf-8"))
    assert saved == report.results
    assert list(saved) == RESULT_KEYS


def test_results_content(run):
    results = run[1].results
    meta = results["meta"]
    assert meta["fast"] is True
    assert meta["seed"] == 42
    assert meta["n_train"] + meta["n_test"] == meta["n_clean"] < meta["n_raw"]
    assert meta["thresholds"] == meta["calibrated_thresholds"]
    assert sum(meta["class_distribution"].values()) == pytest.approx(1.0)
    assert list(meta["versions"]) == ["python", "sklearn", "pandas", "numpy"]
    assert results["cleaning"]["duplicates_removed"] > 0
    for section in ("cv", "test", "complexity"):
        assert list(results[section]) == MODEL_NAMES
    assert results["best_model"] in MODEL_NAMES[1:]
    assert results["scaling"]["sizes"] == FAST_SCALING_SIZES
    assert "fit_exponent" in results["scaling"]["SVM"]
    assert len(results["demo_predictions"]) == 5


def test_all_sanity_checks_pass(run):
    checks = run[1].checks
    assert len(checks) == 10
    assert all(line.startswith("PASS") for line in checks)


def test_results_hold_no_local_paths(run):
    root, _ = run
    text = (root / "outputs" / "results.json").read_text(encoding="utf-8")
    assert str(root) not in text


def test_command_line_without_scaling(run, tmp_path, capsys, monkeypatch):
    root, _ = run
    monkeypatch.chdir(tmp_path)
    code = main(["--fast", "--no-scaling", "--data-dir", str(root / "data")])
    printed = capsys.readouterr().out
    assert code == 0
    results = json.loads((tmp_path / "outputs" / "results.json").read_text(encoding="utf-8"))
    assert results["scaling"] == {"sizes": []}
    assert not list((tmp_path / "outputs" / "figures").glob("scaling_*"))
    assert "Best model" in printed
    assert "outputs/results.json" in printed
    assert "PASS" in printed
    assert str(tmp_path) not in printed
    assert str(root) not in printed


def test_command_line_reports_a_broken_workbook(tmp_path, capsys):
    data = tmp_path / "data"
    data.mkdir()
    (data / DEFAULT_DATA_PATH.name).write_text("not a workbook", encoding="utf-8")
    code = main(["--fast", "--data-dir", str(data), "--output-dir", str(tmp_path / "out")])
    error = capsys.readouterr().err
    assert code == 1
    assert "not a valid Excel workbook" in error
    assert str(tmp_path) not in error


def test_command_line_reports_an_unusable_directory(tmp_path, capsys):
    blocker = tmp_path / "file"
    blocker.write_text("", encoding="utf-8")
    code = main(["--fast", "--data-dir", str(tmp_path / "data"), "--output-dir", str(blocker)])
    error = capsys.readouterr().err
    assert code == 1
    assert error.startswith("error:")
    assert str(tmp_path) not in error
