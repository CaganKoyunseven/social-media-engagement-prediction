"""Tests for the complexity table, the measurements and the scaling experiment."""

import json

import matplotlib.pyplot as plt
import numpy as np
import pytest
from sklearn.dummy import DummyClassifier
from sklearn.pipeline import Pipeline
from threadpoolctl import threadpool_info

from engagement.cleaning import clean_dataset
from engagement.complexity import (
    fit_scaling_exponents,
    measure_models,
    measurements_table,
    plot_fit_predict_times,
    plot_model_sizes,
    plot_scaling_figures,
    run_scaling_experiment,
    scaling_exponents_table,
    scaling_results_table,
    theoretical_complexity_table,
)
from engagement.config import FAST_SCALING_SIZES, MODEL_NAMES, SCALING_SIZES, SEED
from engagement.data import generate_dataset
from engagement.features import split_data
from engagement.models import get_model_configs, tune_models

SIZES = [100, 200]
SEEN_THREADS: list[int] = []


class ThreadRecorder(DummyClassifier):
    """Baseline that notes how many native threads are allowed while it works."""

    def fit(self, x, y):
        SEEN_THREADS.extend(pool["num_threads"] for pool in threadpool_info())
        return super().fit(x, y)

    def predict(self, x):
        SEEN_THREADS.extend(pool["num_threads"] for pool in threadpool_info())
        return super().predict(x)


@pytest.fixture(scope="module")
def split():
    clean, _ = clean_dataset(generate_dataset(400, SEED))
    return split_data(clean)


@pytest.fixture(scope="module")
def models(split):
    tuned = tune_models(split[0], split[2], get_model_configs(fast=True), n_jobs=1)
    return {name: result.estimator for name, result in tuned.items()}


@pytest.fixture(scope="module")
def measurements(models, split):
    return measure_models(models, split[0], split[2], split[1], repeats=2)


@pytest.fixture(scope="module")
def scaling(models):
    return run_scaling_experiment(models, SIZES, test_size=50)


def test_theory_table_covers_models_preprocessing_and_search():
    table = theoretical_complexity_table()
    assert list(table.columns) == [
        "model", "training_time", "prediction_time", "model_space", "data_structures",
    ]
    assert list(table["model"]) == [*MODEL_NAMES, "Preprocessing", "GridSearchCV"]
    assert not table.isna().any().any()


def test_scaling_sizes_of_the_full_and_fast_runs():
    assert SCALING_SIZES == [500, 1000, 2000, 4000, 8000, 16000]
    assert FAST_SCALING_SIZES == [500, 1000, 2000]


def test_every_model_gets_all_measurements(measurements, split):
    assert list(measurements) == MODEL_NAMES
    keys = {
        "fit_time_s", "predict_time_total_s", "predict_us_per_sample",
        "model_size_kb", "peak_mem_kb",
    }
    for values in measurements.values():
        assert keys <= set(values)
        assert all(values[key] > 0 for key in keys)
        per_sample = 1e6 * values["predict_time_total_s"] / len(split[1])
        assert values["predict_us_per_sample"] == pytest.approx(per_sample)
    json.dumps(measurements)


def test_model_specific_structure_sizes(measurements, models):
    support = int(models["SVM"].named_steps["model"].n_support_.sum())
    assert measurements["SVM"]["n_support_vectors"] == support
    forest = models["Random Forest"].named_steps["model"]
    nodes = sum(tree.tree_.node_count for tree in forest.estimators_)
    assert measurements["Random Forest"]["n_tree_nodes"] == nodes
    assert "n_support_vectors" not in measurements["KNN"]


def test_stored_training_data_makes_knn_larger_than_the_linear_model(measurements):
    knn = measurements["KNN"]["model_size_kb"]
    assert knn > measurements["Logistic Regression"]["model_size_kb"]


def test_measuring_leaves_the_given_models_untouched(models, split):
    linear = models["Logistic Regression"]
    before = linear.named_steps["model"].coef_
    measure_models({"Logistic Regression": linear}, split[0], split[2], split[1], repeats=1)
    assert linear.named_steps["model"].coef_ is before


@pytest.mark.parametrize(
    ("chosen", "repeats", "message"),
    [([], 1, "at least one model"), (["Dummy"], 0, "repeats")],
)
def test_measurements_reject_bad_input(models, split, chosen, repeats, message):
    subset = {name: models[name] for name in chosen}
    with pytest.raises(ValueError, match=message):
        measure_models(subset, split[0], split[2], split[1], repeats=repeats)


def test_scaling_measures_every_size(scaling):
    assert scaling["sizes"] == SIZES
    assert list(scaling) == ["sizes", *MODEL_NAMES]
    for name in MODEL_NAMES:
        entry = scaling[name]
        for key in ("fit_times", "predict_times", "sizes_kb"):
            assert len(entry[key]) == len(SIZES)
            assert all(value > 0 for value in entry[key])
        assert entry["skipped_sizes"] == []
    assert scaling["KNN"]["sizes_kb"][1] > scaling["KNN"]["sizes_kb"][0]


def test_slow_models_skip_the_larger_sizes(models):
    chosen = {"Logistic Regression": models["Logistic Regression"]}
    result = run_scaling_experiment(chosen, SIZES, test_size=50, budget_s=0.0)
    entry = result["Logistic Regression"]
    assert len(entry["fit_times"]) == 1
    assert entry["skipped_sizes"] == SIZES[1:]


@pytest.mark.parametrize("sizes", [[], [200, 100], [100, 100], [0, 100]])
def test_scaling_rejects_bad_sizes(models, sizes):
    with pytest.raises(ValueError, match="sizes"):
        run_scaling_experiment(models, sizes, test_size=50)


def test_scaling_needs_models():
    with pytest.raises(ValueError, match="at least one model"):
        run_scaling_experiment({}, SIZES)


def test_exponents_are_the_log_log_slopes():
    sizes = [100, 200, 400]
    raw = {
        "sizes": sizes,
        "A": {
            "fit_times": [1e-9 * n**2 for n in sizes],
            "predict_times": [0.5, 0.5, 0.5],
            "sizes_kb": [1.0, 2.0, 4.0],
            "skipped_sizes": [],
        },
    }
    result = fit_scaling_exponents(raw)
    assert result["A"]["fit_exponent"] == pytest.approx(2.0)
    assert result["A"]["predict_exponent"] == pytest.approx(0.0, abs=1e-9)
    assert "fit_exponent" not in raw["A"]


def test_exponent_uses_only_the_measured_sizes():
    raw = {"sizes": [100, 200, 400], "A": {"fit_times": [1.0, 2.0], "predict_times": [1.0, 2.0]}}
    assert fit_scaling_exponents(raw)["A"]["fit_exponent"] == pytest.approx(1.0)


def test_exponent_is_missing_with_a_single_point():
    raw = {"sizes": [100, 200], "A": {"fit_times": [1.0], "predict_times": [1.0]}}
    result = fit_scaling_exponents(raw)["A"]
    assert result["fit_exponent"] is None
    assert result["predict_exponent"] is None


def test_tables(measurements, scaling):
    measured = measurements_table(measurements)
    assert list(measured["model"]) == MODEL_NAMES
    long = scaling_results_table(scaling)
    assert list(long.columns) == ["model", "n", "fit_time_s", "predict_time_s", "model_size_kb"]
    assert len(long) == len(MODEL_NAMES) * len(SIZES)
    exponents = scaling_exponents_table(fit_scaling_exponents(scaling))
    assert list(exponents.columns) == ["model", "fit_exponent", "predict_exponent"]
    assert np.isfinite(exponents["fit_exponent"].astype(float)).all()


def test_figures_are_saved_and_closed(measurements, scaling, tmp_path):
    paths = [
        plot_fit_predict_times(measurements, tmp_path / "times.png"),
        plot_model_sizes(measurements, tmp_path / "sizes.png"),
        *plot_scaling_figures(fit_scaling_exponents(scaling), tmp_path),
    ]
    assert [path.name for path in paths[2:]] == [
        "scaling_fit_time.png", "scaling_predict_time.png", "scaling_model_size.png",
    ]
    assert all(path.stat().st_size > 1000 for path in paths)
    assert not plt.get_fignums()


@pytest.mark.parametrize("experiment", ["measurements", "scaling"])
def test_timings_run_on_a_single_thread(models, split, experiment):
    recorder = Pipeline(
        [("preprocess", models["Dummy"].named_steps["preprocess"]), ("model", ThreadRecorder())]
    )
    SEEN_THREADS.clear()
    if experiment == "measurements":
        measure_models({"Dummy": recorder}, split[0], split[2], split[1], repeats=1)
    else:
        run_scaling_experiment({"Dummy": recorder}, SIZES, test_size=50)
    assert set(SEEN_THREADS) == {1}
