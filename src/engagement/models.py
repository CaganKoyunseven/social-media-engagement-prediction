"""Model definitions and cross-validated hyperparameter tuning."""

import time
from dataclasses import dataclass

import pandas as pd
from sklearn.base import BaseEstimator, clone
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC

from engagement.config import (
    CV_FOLDS,
    CV_SCORING,
    FAST_MODEL_GRIDS,
    LOGISTIC_MAX_ITER,
    MODEL_GRIDS,
    SCALER_PARAM,
    SEED,
)
from engagement.features import build_preprocessor, make_scaler


@dataclass
class ModelConfig:
    """An unfitted classifier and the grid searched for it."""

    estimator: BaseEstimator
    grid: dict[str, list]


@dataclass
class TuningResult:
    """The best pipeline of one grid search and its cross-validation scores."""

    estimator: Pipeline
    best_params: dict
    cv_f1_macro_mean: float
    cv_f1_macro_std: float
    train_f1_macro_mean: float
    tuning_time_s: float


def _build_estimators() -> dict[str, BaseEstimator]:
    return {
        "Dummy": DummyClassifier(strategy="most_frequent"),
        "Logistic Regression": LogisticRegression(max_iter=LOGISTIC_MAX_ITER, random_state=SEED),
        # Brute force keeps the measured cost equal to the textbook O(n * d) query.
        "KNN": KNeighborsClassifier(algorithm="brute"),
        "SVM": SVC(kernel="rbf", random_state=SEED),
        # One job per forest: the grid search already runs in parallel.
        "Random Forest": RandomForestClassifier(random_state=SEED, n_jobs=1),
    }


def _pipeline_grid(grid: dict[str, list]) -> dict[str, list]:
    """Translate short parameter names into pipeline parameter names."""
    translated = {}
    for name, values in grid.items():
        if name == "scaler":
            translated[SCALER_PARAM] = [make_scaler(value) for value in values]
        else:
            translated[f"model__{name}"] = list(values)
    return translated


def get_model_configs(fast: bool = False) -> dict[str, ModelConfig]:
    """The baseline and the four classifiers with their search grids.

    Args:
        fast: use the reduced grids meant for quick runs and tests.
    """
    grids = FAST_MODEL_GRIDS if fast else MODEL_GRIDS
    return {
        name: ModelConfig(estimator, _pipeline_grid(grids[name]))
        for name, estimator in _build_estimators().items()
    }


def _readable_params(params: dict) -> dict:
    """Strip the pipeline prefixes and replace scaler objects with their names."""
    readable = {}
    for key, value in params.items():
        if key == SCALER_PARAM:
            readable["scaler"] = "minmax" if type(value).__name__ == "MinMaxScaler" else "standard"
        else:
            readable[key.removeprefix("model__")] = value
    return readable


def _tune_model(
    x_train: pd.DataFrame, y_train: pd.Series, config: ModelConfig, n_jobs: int
) -> TuningResult:
    pipeline = Pipeline(
        [("preprocess", build_preprocessor()), ("model", clone(config.estimator))]
    )
    search = GridSearchCV(
        pipeline,
        config.grid,
        cv=StratifiedKFold(CV_FOLDS, shuffle=True, random_state=SEED),
        scoring=CV_SCORING,
        n_jobs=n_jobs,
        return_train_score=True,
    )
    start = time.perf_counter()
    search.fit(x_train, y_train)
    elapsed = time.perf_counter() - start
    scores = search.cv_results_
    best = search.best_index_
    return TuningResult(
        estimator=search.best_estimator_,
        best_params=_readable_params(search.best_params_),
        cv_f1_macro_mean=float(scores["mean_test_score"][best]),
        cv_f1_macro_std=float(scores["std_test_score"][best]),
        train_f1_macro_mean=float(scores["mean_train_score"][best]),
        tuning_time_s=elapsed,
    )


def tune_models(
    x_train: pd.DataFrame,
    y_train: pd.Series,
    configs: dict[str, ModelConfig],
    n_jobs: int = -1,
) -> dict[str, TuningResult]:
    """Grid-search every model with stratified cross-validation on the training data.

    Raises:
        ValueError: if no model is configured.
    """
    if not configs:
        raise ValueError("configs must contain at least one model")
    return {
        name: _tune_model(x_train, y_train, config, n_jobs) for name, config in configs.items()
    }


def cv_summary_table(results: dict[str, TuningResult]) -> pd.DataFrame:
    """One row per model with its cross-validation scores and best parameters."""
    rows = [
        {
            "model": name,
            "cv_f1_macro_mean": result.cv_f1_macro_mean,
            "cv_f1_macro_std": result.cv_f1_macro_std,
            "train_f1_macro_mean": result.train_f1_macro_mean,
            "tuning_time_s": result.tuning_time_s,
            "best_params": str(result.best_params),
        }
        for name, result in results.items()
    ]
    return pd.DataFrame(rows)
