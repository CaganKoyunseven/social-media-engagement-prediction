"""Tests for model configuration and hyperparameter tuning."""

import json

import pytest
from sklearn.model_selection import ParameterGrid

from engagement.cleaning import clean_dataset
from engagement.config import MODEL_NAMES, SCALER_PARAM, SEED
from engagement.data import generate_dataset
from engagement.features import split_data
from engagement.models import cv_summary_table, get_model_configs, tune_models


@pytest.fixture(scope="module")
def split():
    clean, _ = clean_dataset(generate_dataset(400, SEED))
    return split_data(clean)


@pytest.fixture(scope="module")
def tuned(split):
    x_train, _, y_train, _ = split
    return tune_models(x_train, y_train, get_model_configs(fast=True), n_jobs=1)


@pytest.mark.parametrize(
    ("name", "combinations"),
    [
        ("Dummy", 1),
        ("Logistic Regression", 20),
        ("KNN", 56),
        ("SVM", 64),
        ("Random Forest", 36),
    ],
)
def test_full_grids_have_the_specified_size(name, combinations):
    assert len(ParameterGrid(get_model_configs()[name].grid)) == combinations


def test_scaler_is_tuned_only_for_distance_and_margin_models():
    tuned_scaler = {name for name, c in get_model_configs().items() if SCALER_PARAM in c.grid}
    assert tuned_scaler == {"Logistic Regression", "KNN", "SVM"}


def test_estimator_settings():
    configs = get_model_configs()
    assert list(configs) == MODEL_NAMES
    assert configs["Dummy"].estimator.strategy == "most_frequent"
    assert configs["Logistic Regression"].estimator.max_iter == 2000
    assert configs["KNN"].estimator.algorithm == "brute"
    assert configs["SVM"].estimator.kernel == "rbf"
    assert configs["Random Forest"].estimator.n_jobs == 1
    for name in ("Logistic Regression", "SVM", "Random Forest"):
        assert configs[name].estimator.random_state == SEED


def test_fast_grids_are_smaller_subsets():
    full, fast = get_model_configs(), get_model_configs(fast=True)
    for name, config in fast.items():
        assert len(ParameterGrid(config.grid)) <= 4
        for key, values in config.grid.items():
            allowed = [repr(value) for value in full[name].grid[key]]
            assert all(repr(value) in allowed for value in values)


def test_tuning_returns_fitted_pipelines_and_scores(split, tuned):
    x_test = split[1]
    assert list(tuned) == MODEL_NAMES
    for result in tuned.values():
        assert len(result.estimator.predict(x_test)) == len(x_test)
        assert 0 <= result.cv_f1_macro_mean <= 1
        assert result.cv_f1_macro_std >= 0
        assert 0 <= result.train_f1_macro_mean <= 1
        assert result.tuning_time_s > 0
        json.dumps(result.best_params)


def test_best_params_use_short_readable_names(tuned):
    assert tuned["Dummy"].best_params == {}
    params = tuned["Logistic Regression"].best_params
    assert set(params) == {"C", "scaler"}
    assert params["scaler"] in {"standard", "minmax"}


def test_tuning_is_reproducible(split, tuned):
    x_train, _, y_train, _ = split
    configs = {"Random Forest": get_model_configs(fast=True)["Random Forest"]}
    again = tune_models(x_train, y_train, configs, n_jobs=1)["Random Forest"]
    assert again.cv_f1_macro_mean == tuned["Random Forest"].cv_f1_macro_mean
    assert again.best_params == tuned["Random Forest"].best_params


def test_tuning_does_not_modify_the_configuration(split):
    x_train, _, y_train, _ = split
    configs = {"Logistic Regression": get_model_configs(fast=True)["Logistic Regression"]}
    tune_models(x_train, y_train, configs, n_jobs=1)
    assert not hasattr(configs["Logistic Regression"].estimator, "coef_")


def test_tuning_rejects_an_empty_configuration(split):
    with pytest.raises(ValueError, match="at least one model"):
        tune_models(split[0], split[2], {})


def test_summary_table_has_one_row_per_model(tuned):
    table = cv_summary_table(tuned)
    assert list(table["model"]) == MODEL_NAMES
    assert {"cv_f1_macro_mean", "cv_f1_macro_std", "train_f1_macro_mean", "best_params"} <= set(
        table.columns
    )
