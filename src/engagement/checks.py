"""Sanity checks that prove a finished run behaves as intended."""

import json
from dataclasses import dataclass
from pathlib import Path

import pandas as pd
from sklearn.pipeline import Pipeline

from engagement.config import (
    BASELINE_MODEL,
    BEST_F1_RANGE,
    CLASS_ORDER,
    ID_COLUMN,
    LABEL_COLUMN,
    N_TRANSFORMED_FEATURES,
    OUTCOME_COLUMNS,
    RESULT_KEYS,
    STRATIFICATION_TOLERANCE,
)


class SanityCheckError(RuntimeError):
    """A property that every run must have does not hold."""


@dataclass
class CheckContext:
    """The pieces of a finished run that the checks look at."""

    clean: pd.DataFrame
    x_train: pd.DataFrame
    x_test: pd.DataFrame
    y_train: pd.Series
    y_test: pd.Series
    best_pipeline: Pipeline
    best_model: str
    metrics: dict[str, dict]
    rejected_inputs: list[dict]
    results_path: Path


def _require(condition: bool, failure: str) -> None:
    if not condition:
        raise SanityCheckError(failure)


def _check_leakage(context: CheckContext) -> str:
    forbidden = {*OUTCOME_COLUMNS, ID_COLUMN, LABEL_COLUMN}
    leaked = sorted(forbidden & {*context.x_train.columns, *context.x_test.columns})
    _require(not leaked, f"leakage columns used as features: {', '.join(leaked)}")
    return "no leakage or ID column among the features"


def _check_duplicates(context: CheckContext) -> str:
    count = int(context.clean.duplicated().sum())
    _require(count == 0, f"{count} duplicate row(s) left after cleaning")
    return "no duplicate rows after cleaning"


def _check_labels(context: CheckContext) -> str:
    labels = pd.concat([context.clean[LABEL_COLUMN], context.y_train, context.y_test])
    _require(bool(labels.isin(CLASS_ORDER).all()), "missing or unknown label in the data")
    return "every row has a valid label"


def _check_disjoint(context: CheckContext) -> str:
    shared = context.x_train.index.intersection(context.x_test.index)
    complete = len(context.x_train) + len(context.x_test) == len(context.clean)
    _require(shared.empty and complete, "train and test rows are not a disjoint split")
    return "train and test sets are disjoint and cover the data"


def _check_stratification(context: CheckContext) -> str:
    overall = context.clean[LABEL_COLUMN].value_counts(normalize=True)
    for labels in (context.y_train, context.y_test):
        shares = labels.value_counts(normalize=True).reindex(overall.index, fill_value=0.0)
        gap = float((shares - overall).abs().max())
        _require(
            gap <= STRATIFICATION_TOLERANCE,
            f"split is not stratified: class share differs by {gap:.1%}",
        )
    return "class shares of train and test are within 1 point of the whole data"


def _check_feature_count(context: CheckContext) -> str:
    names = context.best_pipeline.named_steps["preprocess"].get_feature_names_out()
    _require(
        len(names) == N_TRANSFORMED_FEATURES,
        f"expected {N_TRANSFORMED_FEATURES} transformed features, got {len(names)}",
    )
    return f"preprocessing produces {N_TRANSFORMED_FEATURES} features"


def _check_baseline(context: CheckContext) -> str:
    floor = context.metrics[BASELINE_MODEL]["f1_macro"]
    weak = [
        name for name, values in context.metrics.items()
        if name != BASELINE_MODEL and values["f1_macro"] <= floor
    ]
    _require(not weak, f"not better than the baseline: {', '.join(weak)}")
    return "every model beats the baseline macro F1"


def _check_best_score(context: CheckContext) -> str:
    low, high = BEST_F1_RANGE
    score = context.metrics[context.best_model]["f1_macro"]
    _require(low <= score <= high, f"best macro F1 {score:.3f} is outside the range {low}-{high}")
    return f"best macro F1 {score:.3f} lies in the expected range {low}-{high}"


def _check_rejections(context: CheckContext) -> str:
    accepted = [row["case"] for row in context.rejected_inputs if not row["rejected"]]
    _require(
        bool(context.rejected_inputs) and not accepted,
        f"invalid input was not rejected: {', '.join(accepted) or 'no case was tried'}",
    )
    return f"all {len(context.rejected_inputs)} invalid inputs are rejected"


def _check_results_file(context: CheckContext) -> str:
    name = context.results_path.name
    try:
        saved = json.loads(context.results_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise SanityCheckError(f"results file {name} cannot be loaded") from error
    missing = [key for key in RESULT_KEYS if key not in saved]
    _require(not missing, f"results file {name} lacks section(s): {', '.join(missing)}")
    return f"{name} can be loaded again and has every section"


def run_sanity_checks(context: CheckContext) -> list[str]:
    """Run every check in order.

    Returns:
        One "PASS: ..." line per check.

    Raises:
        SanityCheckError: at the first check that fails.
    """
    checks = [
        _check_leakage, _check_duplicates, _check_labels, _check_disjoint,
        _check_stratification, _check_feature_count, _check_baseline, _check_best_score,
        _check_rejections, _check_results_file,
    ]
    return [f"PASS: {check(context)}" for check in checks]
