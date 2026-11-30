"""Tests for test-set metrics, model comparison, ablation and their figures."""

import matplotlib.pyplot as plt
import numpy as np
import pytest

from engagement.cleaning import clean_dataset
from engagement.config import CLASS_ORDER, FEATURE_SETS, SEED
from engagement.data import generate_dataset
from engagement.evaluation import (
    ablation_table,
    classification_report_table,
    compute_feature_importance,
    evaluate_models,
    feature_importance_table,
    metrics_table,
    plot_ablation,
    plot_confusion_matrices,
    plot_feature_importance,
    plot_model_comparison,
    run_ablation,
    select_best_model,
    severe_error_rate,
)
from engagement.features import split_data
from engagement.models import get_model_configs, tune_models

NAMES = ["Dummy", "Logistic Regression"]


@pytest.fixture(scope="module")
def split():
    clean, _ = clean_dataset(generate_dataset(400, SEED))
    return split_data(clean)


@pytest.fixture(scope="module")
def tuned(split):
    configs = get_model_configs(fast=True)
    return tune_models(split[0], split[2], {name: configs[name] for name in NAMES}, n_jobs=1)


@pytest.fixture(scope="module")
def models(tuned):
    return {name: result.estimator for name, result in tuned.items()}


@pytest.fixture(scope="module")
def metrics(models, split):
    return evaluate_models(models, split[1], split[3])


def test_severe_error_rate_counts_only_low_high_confusions():
    truth = ["Low", "Low", "High", "High", "Medium"]
    predicted = ["High", "Medium", "Low", "High", "High"]
    assert severe_error_rate(truth, predicted) == pytest.approx(2 / 5)


@pytest.mark.parametrize(
    ("truth", "predicted", "message"),
    [
        ([], [], "empty"),
        (["Low"], ["Low", "High"], "same length"),
        (["Low"], ["Viral"], "unknown label"),
    ],
)
def test_severe_error_rate_rejects_bad_input(truth, predicted, message):
    with pytest.raises(ValueError, match=message):
        severe_error_rate(truth, predicted)


def test_metrics_of_the_majority_class_baseline(metrics, split):
    y_test = split[3]
    share = (y_test == "Low").mean()
    baseline = metrics["Dummy"]
    assert baseline["accuracy"] == pytest.approx(share)
    assert baseline["precision_macro"] == pytest.approx(share / 3)
    assert baseline["recall_macro"] == pytest.approx(1 / 3)
    assert baseline["f1_macro"] == pytest.approx(2 * share / (1 + share) / 3)
    assert baseline["f1_weighted"] == pytest.approx(share * 2 * share / (1 + share))
    assert baseline["severe_error_rate"] == pytest.approx((y_test == "High").mean())


def test_per_class_metrics_follow_the_class_order(metrics, split):
    per_class = metrics["Logistic Regression"]["per_class"]
    assert list(per_class) == CLASS_ORDER
    for label, values in per_class.items():
        assert set(values) == {"precision", "recall", "f1", "support"}
        assert values["support"] == int((split[3] == label).sum())


def test_tables(metrics):
    summary = metrics_table(metrics)
    assert list(summary["model"]) == NAMES
    assert "per_class" not in summary.columns
    report = classification_report_table(metrics)
    assert len(report) == len(NAMES) * len(CLASS_ORDER)
    assert list(report.columns) == ["model", "class", "precision", "recall", "f1", "support"]


def test_best_model_has_the_highest_macro_f1():
    scores = {"A": {"f1_macro": 0.7}, "B": {"f1_macro": 0.8}}
    assert select_best_model(scores, {"A": 0.1, "B": 9.0}) == "B"


def test_tie_is_broken_by_prediction_time():
    scores = {"A": {"f1_macro": 0.8}, "B": {"f1_macro": 0.8}}
    assert select_best_model(scores, {"A": 0.5, "B": 0.1}) == "B"
    assert select_best_model(scores) == "A"


def test_best_model_needs_metrics():
    with pytest.raises(ValueError, match="no metrics"):
        select_best_model({})


def test_ablation_compares_base_and_full_features(tuned, metrics, split):
    x_train, x_test, y_train, y_test = split
    before = tuned["Logistic Regression"].estimator.named_steps["model"].coef_.copy()
    result = run_ablation(tuned, x_train, y_train, x_test, y_test)
    assert list(result) == ["Logistic Regression"]
    row = result["Logistic Regression"]
    assert row["full_f1_macro"] == pytest.approx(metrics["Logistic Regression"]["f1_macro"])
    assert 0 <= row["base_f1_macro"] <= 1
    assert row["base_f1_macro"] != row["full_f1_macro"]
    after = tuned["Logistic Regression"].estimator.named_steps["model"].coef_
    np.testing.assert_array_equal(before, after)
    table = ablation_table(result)
    assert list(table.columns) == ["model", "base_f1_macro", "full_f1_macro"]


def test_figures_are_saved_and_closed(models, metrics, split, tmp_path):
    ablation = {"Logistic Regression": {"base_f1_macro": 0.5, "full_f1_macro": 0.6}}
    paths = [
        plot_confusion_matrices(models, split[1], split[3], tmp_path / "matrices.png"),
        plot_model_comparison(metrics, tmp_path / "comparison.png"),
        plot_ablation(ablation, tmp_path / "ablation.png"),
    ]
    assert all(path.stat().st_size > 1000 for path in paths)
    assert not plt.get_fignums()


def test_confusion_matrices_work_for_a_single_model(models, split, tmp_path):
    one = {"Dummy": models["Dummy"]}
    assert plot_confusion_matrices(one, split[1], split[3], tmp_path / "one.png").is_file()


def test_evaluation_needs_models(split):
    with pytest.raises(ValueError, match="at least one model"):
        evaluate_models({}, split[1], split[3])


@pytest.fixture(scope="module")
def importance(split):
    x_train, x_test, y_train, y_test = split
    configs = get_model_configs(fast=True)
    names = ["Logistic Regression", "Random Forest"]
    fitted = tune_models(x_train, y_train, {name: configs[name] for name in names}, n_jobs=1)
    best, forest = (fitted[name].estimator for name in names)
    return compute_feature_importance(best, forest, x_test, y_test, n_repeats=3)


def test_importance_is_reported_per_raw_feature(importance):
    assert list(importance) == ["permutation", "rf_impurity"]
    for scores in importance.values():
        assert sorted(scores) == sorted(FEATURE_SETS["full"])
        assert list(scores.values()) == sorted(scores.values(), reverse=True)


def test_impurity_importance_of_encoded_columns_is_added_up(importance):
    assert sum(importance["rf_impurity"].values()) == pytest.approx(1.0)
    assert importance["rf_impurity"]["content_type"] > 0
    assert importance["rf_impurity"]["post_hour"] > 0


def test_permutation_importance_finds_an_informative_feature(importance):
    assert importance["permutation"]["content_type"] > 0


def test_importance_needs_a_tree_ensemble(models, split):
    linear = models["Logistic Regression"]
    with pytest.raises(ValueError, match="impurity"):
        compute_feature_importance(linear, linear, split[1], split[3], n_repeats=1)


def test_importance_table_and_figure(importance, tmp_path):
    table = feature_importance_table(importance)
    assert list(table.columns) == ["feature", "permutation", "rf_impurity"]
    assert len(table) == len(FEATURE_SETS["full"])
    assert plot_feature_importance(importance, tmp_path / "importance.png").stat().st_size > 1000
    assert not plt.get_fignums()
