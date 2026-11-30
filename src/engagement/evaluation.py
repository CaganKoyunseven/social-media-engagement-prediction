"""Test-set evaluation, model comparison, feature importance and ablation."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from sklearn.base import clone
from sklearn.inspection import permutation_importance
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
)
from sklearn.pipeline import Pipeline

from engagement.config import (
    BASELINE_MODEL,
    CLASS_ORDER,
    COMPARISON_COLORS,
    CV_SCORING,
    FEATURE_LABELS,
    FEATURE_SETS,
    FIGURES_DIR,
    PERMUTATION_REPEATS,
    SEED,
    SEQUENTIAL_COLORS,
)
from engagement.eda import finalize_figure, new_figure
from engagement.features import build_preprocessor
from engagement.models import TuningResult


def severe_error_rate(y_true: object, y_pred: object) -> float:
    """Share of all predictions that confuse Low with High.

    Raises:
        ValueError: if the inputs are empty, differ in length or contain unknown labels.
    """
    truth, predicted = np.asarray(y_true, dtype=object), np.asarray(y_pred, dtype=object)
    if len(truth) != len(predicted):
        raise ValueError("y_true and y_pred must have the same length")
    if not len(truth):
        raise ValueError("y_true and y_pred are empty")
    unknown = (set(truth) | set(predicted)) - set(CLASS_ORDER)
    if unknown:
        raise ValueError(f"unknown label(s): {', '.join(sorted(map(str, unknown)))}")
    low, high = CLASS_ORDER[0], CLASS_ORDER[-1]
    severe = ((truth == low) & (predicted == high)) | ((truth == high) & (predicted == low))
    return float(severe.mean())


def _score_predictions(y_true: pd.Series, y_pred: np.ndarray) -> dict:
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=CLASS_ORDER, zero_division=0
    )
    per_class = {
        label: {
            "precision": float(precision[i]),
            "recall": float(recall[i]),
            "f1": float(f1[i]),
            "support": int(support[i]),
        }
        for i, label in enumerate(CLASS_ORDER)
    }
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "f1_macro": float(f1.mean()),
        "f1_weighted": float(
            f1_score(y_true, y_pred, labels=CLASS_ORDER, average="weighted", zero_division=0)
        ),
        "precision_macro": float(precision.mean()),
        "recall_macro": float(recall.mean()),
        "severe_error_rate": severe_error_rate(y_true, y_pred),
        "per_class": per_class,
    }


def _require_models(models: dict) -> None:
    if not models:
        raise ValueError("models must contain at least one model")


def evaluate_models(
    models: dict[str, Pipeline], x_test: pd.DataFrame, y_test: pd.Series
) -> dict[str, dict]:
    """Test-set metrics of every fitted model.

    Raises:
        ValueError: if no model is given.
    """
    _require_models(models)
    return {
        name: _score_predictions(y_test, model.predict(x_test)) for name, model in models.items()
    }


def select_best_model(
    metrics: dict[str, dict], predict_times: dict[str, float] | None = None
) -> str:
    """Name of the model with the highest macro F1; ties go to the faster predictor.

    Raises:
        ValueError: if there are no metrics.
    """
    if not metrics:
        raise ValueError("no metrics to choose from")
    times = predict_times or {}
    return max(metrics, key=lambda name: (metrics[name]["f1_macro"], -times.get(name, 0.0)))


def metrics_table(metrics: dict[str, dict]) -> pd.DataFrame:
    """One row of overall test metrics per model."""
    rows = [
        {"model": name, **{key: value for key, value in values.items() if key != "per_class"}}
        for name, values in metrics.items()
    ]
    return pd.DataFrame(rows)


def classification_report_table(metrics: dict[str, dict]) -> pd.DataFrame:
    """Per-class precision, recall, F1 and support of every model."""
    rows = [
        {"model": name, "class": label, **scores}
        for name, values in metrics.items()
        for label, scores in values["per_class"].items()
    ]
    return pd.DataFrame(rows)


def _draw_matrix(ax: plt.Axes, values: np.ndarray, fmt: str, limit: float) -> None:
    """Draw one annotated confusion matrix on a shared color scale."""
    cmap = LinearSegmentedColormap.from_list("blues", SEQUENTIAL_COLORS)
    ax.imshow(values, cmap=cmap, vmin=0, vmax=limit)
    for (row, column), value in np.ndenumerate(values):
        color = "white" if value > limit / 2 else "#191919"
        ax.text(column, row, format(value, fmt), ha="center", va="center", color=color)
    ax.set_xticks(range(len(CLASS_ORDER)), CLASS_ORDER, fontsize=8)
    ax.set_yticks(range(len(CLASS_ORDER)), CLASS_ORDER, fontsize=8)
    ax.set_xlabel("Predicted")


def plot_confusion_matrices(
    models: dict[str, Pipeline],
    x_test: pd.DataFrame,
    y_test: pd.Series,
    path: Path | str = FIGURES_DIR / "confusion_matrices.png",
) -> Path:
    """Confusion matrices of all models: counts on top, row-normalized below."""
    _require_models(models)
    fig, axes = plt.subplots(2, len(models), figsize=(3 * len(models), 6.4), squeeze=False)
    fig.suptitle("Confusion matrices on the test set")
    for column, (name, model) in enumerate(models.items()):
        counts = confusion_matrix(y_test, model.predict(x_test), labels=CLASS_ORDER)
        shares = counts / np.maximum(counts.sum(axis=1, keepdims=True), 1)
        _draw_matrix(axes[0, column], counts, "d", counts.sum(axis=1).max())
        _draw_matrix(axes[1, column], shares, ".0%", 1.0)
        axes[0, column].set_title(name, fontsize=10)
    axes[0, 0].set_ylabel("True level (posts)")
    axes[1, 0].set_ylabel("True level (share of row)")
    return finalize_figure(fig, path)


def _plot_paired_bars(
    table: pd.DataFrame, title: str, ylabel: str, path: Path | str
) -> Path:
    """Grouped bars for a table with one row per model and two score columns."""
    fig, ax = new_figure(title, "Model", ylabel, (9, 4.5))
    positions = np.arange(len(table))
    width = 0.38
    for index, column in enumerate(table.columns):
        offset = (index - 0.5) * width
        bars = ax.bar(
            positions + offset, table[column], width * 0.94, label=column,
            color=COMPARISON_COLORS[index],
        )
        ax.bar_label(bars, fmt="%.2f", padding=2, fontsize=8)
    ax.set_xticks(positions, table.index)
    ax.set_ylim(0, 1)
    ax.grid(axis="x", visible=False)
    ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1), frameon=False)
    return finalize_figure(fig, path)


def plot_model_comparison(
    metrics: dict[str, dict], path: Path | str = FIGURES_DIR / "model_comparison.png"
) -> Path:
    """Accuracy and macro F1 of every model side by side."""
    table = metrics_table(metrics).set_index("model")[["accuracy", "f1_macro"]]
    table.columns = ["Accuracy", "Macro F1"]
    return _plot_paired_bars(table, "Test performance by model", "Score", path)


def _refit_on_base_features(
    result: TuningResult, x_train: pd.DataFrame, y_train: pd.Series
) -> Pipeline:
    """Refit a tuned model on the three given features with the same hyperparameters."""
    scaler = result.best_params.get("scaler", "standard")
    pipeline = Pipeline(
        [
            ("preprocess", build_preprocessor("base", scaler)),
            ("model", clone(result.estimator.named_steps["model"])),
        ]
    )
    return pipeline.fit(x_train, y_train)


def run_ablation(
    results: dict[str, TuningResult],
    x_train: pd.DataFrame,
    y_train: pd.Series,
    x_test: pd.DataFrame,
    y_test: pd.Series,
) -> dict[str, dict[str, float]]:
    """Test macro F1 of each model with the 3 given features against all 7 features."""
    ablation = {}
    for name, result in results.items():
        if name == BASELINE_MODEL:
            continue
        base = _refit_on_base_features(result, x_train, y_train)
        scores = evaluate_models({"base": base, "full": result.estimator}, x_test, y_test)
        ablation[name] = {f"{key}_f1_macro": scores[key]["f1_macro"] for key in scores}
    return ablation


def ablation_table(ablation: dict[str, dict[str, float]]) -> pd.DataFrame:
    """One row per model with its base and full feature scores."""
    return pd.DataFrame([{"model": name, **scores} for name, scores in ablation.items()])


def plot_ablation(
    ablation: dict[str, dict[str, float]], path: Path | str = FIGURES_DIR / "ablation.png"
) -> Path:
    """Macro F1 with the given features only against the full feature set."""
    table = ablation_table(ablation).set_index("model")
    table.columns = ["3 given features", "All 7 features"]
    return _plot_paired_bars(
        table, "Effect of the extra features", "Test macro F1", path
    )


def _impurity_by_feature(forest: Pipeline) -> dict[str, float]:
    """Impurity importance of the encoded columns, added up per raw feature."""
    model = forest.named_steps["model"]
    if not hasattr(model, "feature_importances_"):
        raise ValueError("impurity importance needs a fitted tree ensemble")
    encoded = forest.named_steps["preprocess"].get_feature_names_out()
    totals = dict.fromkeys(FEATURE_SETS["full"], 0.0)
    for name, value in zip(encoded, model.feature_importances_, strict=True):
        # The two cyclical columns are named after the hour, not after "post_hour".
        raw = "post_hour" if name.startswith("hour_") else next(
            feature for feature in totals if name == feature or name.startswith(f"{feature}_")
        )
        totals[raw] += float(value)
    return totals


def _sorted_scores(scores: dict[str, float]) -> dict[str, float]:
    return dict(sorted(scores.items(), key=lambda item: item[1], reverse=True))


def compute_feature_importance(
    best: Pipeline,
    forest: Pipeline,
    x_test: pd.DataFrame,
    y_test: pd.Series,
    n_repeats: int = PERMUTATION_REPEATS,
) -> dict[str, dict[str, float]]:
    """Importance of the seven raw features, measured in two ways.

    Args:
        best: fitted pipeline whose test macro F1 is measured while one feature is shuffled.
        forest: fitted random forest pipeline that provides the impurity importance.
        x_test: test features.
        y_test: test labels.
        n_repeats: number of shuffles per feature.

    Raises:
        ValueError: if `forest` has no impurity importance.
    """
    impurity = _impurity_by_feature(forest)
    permuted = permutation_importance(
        best, x_test, y_test, scoring=CV_SCORING, n_repeats=n_repeats, random_state=SEED
    )
    permutation = {
        name: float(value)
        for name, value in zip(x_test.columns, permuted.importances_mean, strict=True)
    }
    return {
        "permutation": _sorted_scores(permutation),
        "rf_impurity": _sorted_scores(impurity),
    }


def feature_importance_table(importance: dict[str, dict[str, float]]) -> pd.DataFrame:
    """One row per feature, ordered by permutation importance."""
    rows = [
        {"feature": name, "permutation": value, "rf_impurity": importance["rf_impurity"][name]}
        for name, value in importance["permutation"].items()
    ]
    return pd.DataFrame(rows)


def plot_feature_importance(
    importance: dict[str, dict[str, float]],
    path: Path | str = FIGURES_DIR / "feature_importance.png",
) -> Path:
    """Permutation and impurity importance side by side, with one panel per measure."""
    table = feature_importance_table(importance).iloc[::-1]
    labels = [FEATURE_LABELS[name] for name in table["feature"]]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), sharey=True)
    fig.suptitle("Feature importance")
    panels = [
        ("permutation", "Best model: drop in test macro F1 when shuffled"),
        ("rf_impurity", "Random forest: share of impurity reduction"),
    ]
    for ax, (column, title), color in zip(axes, panels, COMPARISON_COLORS, strict=True):
        bars = ax.barh(labels, table[column], height=0.6, color=color)
        ax.bar_label(bars, fmt="%.3f", padding=3, fontsize=8)
        ax.set_title(title, fontsize=10)
        ax.set_xlabel("Importance")
        ax.spines[["top", "right"]].set_visible(False)
        ax.margins(x=0.18)
    return finalize_figure(fig, path)
