"""Time and space complexity: theory, measurements and a scaling experiment."""

import pickle
import time
import tracemalloc
from collections.abc import Callable
from functools import partial
from pathlib import Path
from statistics import median

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import NullFormatter
from sklearn.base import clone
from sklearn.pipeline import Pipeline
from threadpoolctl import threadpool_limits

from engagement.cleaning import clean_dataset
from engagement.config import (
    FEATURE_SETS,
    FIGURES_DIR,
    GRID_COLOR,
    LABEL_COLUMN,
    MEASUREMENT_REPEATS,
    MODEL_COLORS,
    MODEL_MARKERS,
    PRIMARY_COLOR,
    SCALING_FIT_BUDGET_S,
    SCALING_FIT_REPEATS,
    SCALING_SIZES,
    SCALING_TEST_SEED,
    SCALING_TEST_SIZE,
    SCALING_TRAIN_SEED,
    THEORETICAL_COMPLEXITY,
    THEORY_COLUMNS,
)
from engagement.data import generate_dataset
from engagement.eda import finalize_figure, new_figure

# Result key, exponent key (if fitted), file name, title and y label of each scaling figure.
SCALING_FIGURES = [
    (
        "fit_times", "fit_exponent", "scaling_fit_time.png",
        "Training time against dataset size", "Fit time (s)",
    ),
    (
        "predict_times", "predict_exponent", "scaling_predict_time.png",
        "Prediction time against dataset size", "Time to predict the test set (s)",
    ),
    (
        "sizes_kb", None, "scaling_model_size.png",
        "Model size against dataset size", "Size (KB)",
    ),
]


def theoretical_complexity_table() -> pd.DataFrame:
    """Big-O time and space of every model, with its main data structures."""
    return pd.DataFrame(THEORETICAL_COMPLEXITY, columns=THEORY_COLUMNS)


def _require_fitted_models(models: dict) -> None:
    if not models:
        raise ValueError("models must contain at least one model")


def _timed(action: Callable[[], object]) -> float:
    """Wall-clock seconds taken by one call."""
    start = time.perf_counter()
    action()
    return time.perf_counter() - start


def _model_size_kb(model: Pipeline) -> float:
    return len(pickle.dumps(model)) / 1024


def _peak_fit_memory_kb(model: Pipeline, x_train: pd.DataFrame, y_train: pd.Series) -> float:
    """Peak traced memory of one fit; allocations inside native code are only partly seen."""
    fresh = clone(model)
    tracemalloc.start()
    try:
        fresh.fit(x_train, y_train)
        return tracemalloc.get_traced_memory()[1] / 1024
    finally:
        tracemalloc.stop()


def _structure_sizes(model: Pipeline) -> dict[str, int]:
    """Number of support vectors or tree nodes, for the models that have them."""
    classifier = model.named_steps["model"]
    if hasattr(classifier, "n_support_"):
        return {"n_support_vectors": int(classifier.n_support_.sum())}
    if hasattr(classifier, "estimators_"):
        nodes = sum(tree.tree_.node_count for tree in classifier.estimators_)
        return {"n_tree_nodes": int(nodes)}
    return {}


def _measure_model(
    model: Pipeline,
    x_train: pd.DataFrame,
    y_train: pd.Series,
    x_test: pd.DataFrame,
    repeats: int,
) -> dict:
    fresh = clone(model)
    fit_time = median(_timed(lambda: fresh.fit(x_train, y_train)) for _ in range(repeats))
    predict_time = median(_timed(lambda: fresh.predict(x_test)) for _ in range(repeats))
    return {
        "fit_time_s": fit_time,
        "predict_time_total_s": predict_time,
        "predict_us_per_sample": 1e6 * predict_time / len(x_test),
        "model_size_kb": _model_size_kb(fresh),
        "peak_mem_kb": _peak_fit_memory_kb(model, x_train, y_train),
        **_structure_sizes(fresh),
    }


def measure_models(
    models: dict[str, Pipeline],
    x_train: pd.DataFrame,
    y_train: pd.Series,
    x_test: pd.DataFrame,
    repeats: int = MEASUREMENT_REPEATS,
) -> dict[str, dict]:
    """Fit time, prediction time, model size and peak fit memory of each tuned model.

    The given pipelines are cloned, so they keep their fitted state. Native libraries
    are limited to one thread, so the numbers reflect the algorithms themselves.

    Args:
        models: pipelines carrying their best hyperparameters.
        x_train: training features.
        y_train: training labels.
        x_test: features whose prediction is timed.
        repeats: timings are the median of this many runs.

    Raises:
        ValueError: if no model is given or `repeats` is below 1.
    """
    _require_fitted_models(models)
    if repeats < 1:
        raise ValueError("repeats must be at least 1")
    with threadpool_limits(limits=1):
        return {
            name: _measure_model(model, x_train, y_train, x_test, repeats)
            for name, model in models.items()
        }


def measurements_table(measurements: dict[str, dict]) -> pd.DataFrame:
    """One row of measured costs per model."""
    return pd.DataFrame([{"model": name, **values} for name, values in measurements.items()])


def _scaling_data(n: int, seed: int) -> tuple[pd.DataFrame, pd.Series]:
    """Model inputs and labels of a noise-free dataset with n posts."""
    clean, _ = clean_dataset(generate_dataset(n, seed, inject_noise=False))
    return clean[FEATURE_SETS["full"]], clean[LABEL_COLUMN]


def _repeat_fit(model: Pipeline, x: pd.DataFrame, y: pd.Series, budget_s: float) -> list[float]:
    """Fit several times for a stable median, but stop once the time budget is used up."""
    times: list[float] = []
    while len(times) < SCALING_FIT_REPEATS and (not times or sum(times) <= budget_s):
        times.append(_timed(lambda: model.fit(x, y)))
    return times


def _scale_model(
    model: Pipeline, datasets: list, x_test: pd.DataFrame, budget_s: float
) -> dict[str, list]:
    entry = {"fit_times": [], "predict_times": [], "sizes_kb": [], "skipped_sizes": []}
    for index, (x_train, y_train) in enumerate(datasets):
        fresh = clone(model)
        fit_times = _repeat_fit(fresh, x_train, y_train, budget_s)
        entry["fit_times"].append(median(fit_times))
        entry["predict_times"].append(
            median(_timed(partial(fresh.predict, x_test)) for _ in range(MEASUREMENT_REPEATS))
        )
        entry["sizes_kb"].append(_model_size_kb(fresh))
        if max(fit_times) > budget_s:
            entry["skipped_sizes"] = [len(x) for x, _ in datasets[index + 1 :]]
            break
    return entry


def run_scaling_experiment(
    models: dict[str, Pipeline],
    sizes: list[int] = SCALING_SIZES,
    test_size: int = SCALING_TEST_SIZE,
    budget_s: float = SCALING_FIT_BUDGET_S,
) -> dict:
    """Measure every model on growing training sets and a fixed test set, on one thread.

    A model whose single fit takes longer than `budget_s` is not run on larger sizes;
    those are listed under "skipped_sizes".

    Raises:
        ValueError: if no model is given or the sizes are not positive and increasing.
    """
    _require_fitted_models(models)
    sizes = list(sizes)
    if not sizes or sizes[0] <= 0 or any(a >= b for a, b in zip(sizes, sizes[1:], strict=False)):
        raise ValueError("sizes must be positive and strictly increasing")
    datasets = [_scaling_data(n, SCALING_TRAIN_SEED) for n in sizes]
    x_test, _ = _scaling_data(test_size, SCALING_TEST_SEED)
    with threadpool_limits(limits=1):
        results = {
            name: _scale_model(model, datasets, x_test, budget_s) for name, model in models.items()
        }
    return {"sizes": sizes, **results}


def _log_log_slope(sizes: list[int], values: list[float]) -> float | None:
    """Slope of log(value) against log(size); needs at least two points."""
    if len(values) < 2:
        return None
    return float(np.polyfit(np.log(sizes[: len(values)]), np.log(values), 1)[0])


def fit_scaling_exponents(scaling: dict) -> dict:
    """Copy of the scaling results with the empirical exponents of fit and prediction time."""
    sizes = scaling["sizes"]
    results = {"sizes": sizes}
    for name, entry in scaling.items():
        if name != "sizes":
            results[name] = {
                **entry,
                "fit_exponent": _log_log_slope(sizes, entry["fit_times"]),
                "predict_exponent": _log_log_slope(sizes, entry["predict_times"]),
            }
    return results


def scaling_results_table(scaling: dict) -> pd.DataFrame:
    """One row per model and measured dataset size."""
    rows = [
        {"model": name, "n": n, "fit_time_s": fit, "predict_time_s": predict, "model_size_kb": kb}
        for name, entry in scaling.items()
        if name != "sizes"
        for n, fit, predict, kb in zip(
            scaling["sizes"], entry["fit_times"], entry["predict_times"], entry["sizes_kb"],
            strict=False,  # skipped sizes have no measurements
        )
    ]
    return pd.DataFrame(rows)


def scaling_exponents_table(scaling: dict) -> pd.DataFrame:
    """Empirical growth exponents per model, from fit_scaling_exponents() results."""
    rows = [
        {
            "model": name,
            "fit_exponent": entry["fit_exponent"],
            "predict_exponent": entry["predict_exponent"],
        }
        for name, entry in scaling.items()
        if name != "sizes"
    ]
    return pd.DataFrame(rows)


def _draw_dots(ax: plt.Axes, values: pd.Series, label_format: str, xlabel: str) -> None:
    """One labeled dot per model on a log axis, because the values span several magnitudes."""
    positions = np.arange(len(values))[::-1]
    ax.scatter(values, positions, s=60, color=PRIMARY_COLOR, zorder=3)
    for value, position in zip(values, positions, strict=True):
        ax.annotate(
            label_format.format(value), (value, position), xytext=(7, 0),
            textcoords="offset points", va="center", fontsize=8,
        )
    ax.set_yticks(positions, values.index)
    ax.set_ylim(-0.6, len(values) - 0.4)
    ax.set_xscale("log")
    ax.set_xlim(values.min() / 2, values.max() * 8)  # room for the labels
    ax.set_xlabel(xlabel)
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_axisbelow(True)
    ax.grid(color=GRID_COLOR, linewidth=0.8)


def plot_fit_predict_times(
    measurements: dict[str, dict], path: Path | str = FIGURES_DIR / "fit_predict_times.png"
) -> Path:
    """Training time and prediction time per sample of every model."""
    table = measurements_table(measurements).set_index("model")
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True)
    fig.suptitle("Measured training and prediction time (log scales)")
    _draw_dots(axes[0], 1000 * table["fit_time_s"], "{:.3g} ms", "Fit time (ms)")
    _draw_dots(
        axes[1], table["predict_us_per_sample"], "{:.3g} µs", "Prediction time per post (µs)"
    )
    return finalize_figure(fig, path)


def plot_model_sizes(
    measurements: dict[str, dict], path: Path | str = FIGURES_DIR / "model_sizes.png"
) -> Path:
    """Serialized size of every fitted pipeline."""
    table = measurements_table(measurements).set_index("model")
    fig, ax = plt.subplots(figsize=(8, 3.8))
    ax.set_title("Size of the fitted pipelines (log scale)", loc="left")
    _draw_dots(ax, table["model_size_kb"], "{:,.1f} KB", "Serialized size (KB)")
    return finalize_figure(fig, path)


def _plot_scaling(
    scaling: dict, key: str, exponent_key: str | None, title: str, ylabel: str, path: Path
) -> Path:
    """Log-log lines of one measured quantity, one line per model."""
    fig, ax = new_figure(title, "Training posts (log scale)", f"{ylabel}, log scale", (9, 4.8))
    for name, entry in scaling.items():
        if name == "sizes":
            continue
        values = entry[key]
        exponent = entry.get(exponent_key)
        label = name if exponent is None else f"{name} (slope {exponent:.2f})"
        ax.plot(
            scaling["sizes"][: len(values)], values, label=label, linewidth=2, markersize=6,
            color=MODEL_COLORS.get(name), marker=MODEL_MARKERS.get(name, "o"),
        )
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xticks(scaling["sizes"], [f"{n:,}" for n in scaling["sizes"]])
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1), frameon=False)
    return finalize_figure(fig, path)


def plot_scaling_figures(scaling: dict, directory: Path | str = FIGURES_DIR) -> list[Path]:
    """Figures of fit time, prediction time and model size against the dataset size."""
    return [
        _plot_scaling(scaling, key, exponent_key, title, ylabel, Path(directory) / filename)
        for key, exponent_key, filename, title, ylabel in SCALING_FIGURES
    ]
