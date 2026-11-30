"""Run every stage of the project and write figures, tables and results.json."""

import json
import platform
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn

from engagement.checks import CheckContext, run_sanity_checks
from engagement.cleaning import clean_dataset, cleaning_summary_table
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
from engagement.config import (
    CLASS_ORDER,
    DEFAULT_DATA_PATH,
    FAST_SCALING_SIZES,
    FIGURES_SUBDIR,
    FOREST_MODEL,
    GENERATION_PARAMS,
    LABEL_COLUMN,
    LOW_MEDIUM_THRESHOLD,
    MEDIUM_HIGH_THRESHOLD,
    OUTPUT_DIR,
    RESULTS_FILE,
    SCALING_SIZES,
    SEED,
    TABLES_SUBDIR,
)
from engagement.data import calibrate_thresholds, load_or_generate_dataset
from engagement.eda import (
    plot_category_content_heatmap,
    plot_class_distribution,
    plot_engagement_by_content_type,
    plot_engagement_by_hour,
    plot_followers_vs_rate,
    plot_missing_values,
)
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
)
from engagement.features import split_data
from engagement.models import TuningResult, cv_summary_table, get_model_configs, tune_models
from engagement.predict import demo_predictions, rejected_demo_inputs


@dataclass
class RunReport:
    """What a pipeline run produced."""

    results: dict
    checks: list[str]
    rejected_inputs: list[dict]


@dataclass
class _Run:
    """State shared by the stages of one run."""

    figures: Path
    tables: Path
    raw: pd.DataFrame
    clean: pd.DataFrame
    cleaning: dict
    x_train: pd.DataFrame
    x_test: pd.DataFrame
    y_train: pd.Series
    y_test: pd.Series

    def write_table(self, table: pd.DataFrame, name: str) -> None:
        table.to_csv(self.tables / f"{name}.csv", index=False)

    def figure(self, name: str) -> Path:
        return self.figures / f"{name}.png"


def _prepare_data(output_dir: Path, data_dir: Path) -> _Run:
    """Create the output folders, then load, clean and split the dataset."""
    figures, tables = output_dir / FIGURES_SUBDIR, output_dir / TABLES_SUBDIR
    for directory in (figures, tables):
        directory.mkdir(parents=True, exist_ok=True)
    raw = load_or_generate_dataset(data_dir / DEFAULT_DATA_PATH.name)
    clean, summary = clean_dataset(raw)
    return _Run(figures, tables, raw, clean, summary, *split_data(clean))


def _explore(run: _Run) -> None:
    plot_missing_values(run.raw, run.figure("missing_values"))
    plot_followers_vs_rate(run.raw, run.figure("followers_vs_rate"))
    plot_class_distribution(run.clean, run.figure("class_distribution"))
    plot_engagement_by_content_type(run.clean, run.figure("engagement_by_content_type"))
    plot_engagement_by_hour(run.clean, run.figure("engagement_by_hour"))
    plot_category_content_heatmap(run.clean, run.figure("category_content_heatmap"))
    run.write_table(cleaning_summary_table(run.cleaning), "cleaning_summary")


def _tune(run: _Run, fast: bool, n_jobs: int) -> dict[str, TuningResult]:
    tuned = tune_models(run.x_train, run.y_train, get_model_configs(fast), n_jobs)
    run.write_table(cv_summary_table(tuned), "cv_results_summary")
    return tuned


def _measure(run: _Run, models: dict) -> dict[str, dict]:
    measurements = measure_models(models, run.x_train, run.y_train, run.x_test)
    run.write_table(theoretical_complexity_table(), "complexity_theory")
    run.write_table(measurements_table(measurements), "complexity_measurements")
    plot_fit_predict_times(measurements, run.figure("fit_predict_times"))
    plot_model_sizes(measurements, run.figure("model_sizes"))
    return measurements


def _evaluate(run: _Run, models: dict, measurements: dict) -> tuple[dict, str]:
    """Test metrics of all models and the name of the best one."""
    metrics = evaluate_models(models, run.x_test, run.y_test)
    times = {name: values["predict_time_total_s"] for name, values in measurements.items()}
    run.write_table(metrics_table(metrics), "test_metrics")
    run.write_table(classification_report_table(metrics), "classification_reports")
    plot_confusion_matrices(
        models, run.x_test, run.y_test, run.figure("confusion_matrices")
    )
    plot_model_comparison(metrics, run.figure("model_comparison"))
    return metrics, select_best_model(metrics, times)


def _analyze_features(run: _Run, tuned: dict, best: str) -> tuple[dict, dict]:
    """Ablation and feature importance."""
    ablation = run_ablation(tuned, run.x_train, run.y_train, run.x_test, run.y_test)
    importance = compute_feature_importance(
        tuned[best].estimator, tuned[FOREST_MODEL].estimator, run.x_test, run.y_test
    )
    run.write_table(ablation_table(ablation), "ablation")
    run.write_table(feature_importance_table(importance), "feature_importance")
    plot_ablation(ablation, run.figure("ablation"))
    plot_feature_importance(importance, run.figure("feature_importance"))
    return ablation, importance


def _scale(run: _Run, models: dict, fast: bool) -> dict:
    sizes = FAST_SCALING_SIZES if fast else SCALING_SIZES
    scaling = fit_scaling_exponents(run_scaling_experiment(models, sizes))
    run.write_table(scaling_results_table(scaling), "scaling_results")
    run.write_table(scaling_exponents_table(scaling), "scaling_exponents")
    plot_scaling_figures(scaling, run.figures)
    return scaling


def _metadata(run: _Run, fast: bool) -> dict:
    shares = run.clean[LABEL_COLUMN].value_counts(normalize=True)
    low, high = calibrate_thresholds()
    return {
        "seed": SEED,
        "fast": fast,
        "n_raw": len(run.raw),
        "n_clean": len(run.clean),
        "n_train": len(run.x_train),
        "n_test": len(run.x_test),
        "thresholds": {"low_medium": LOW_MEDIUM_THRESHOLD, "medium_high": MEDIUM_HIGH_THRESHOLD},
        "calibrated_thresholds": {"low_medium": low, "medium_high": high},
        "class_distribution": {label: float(shares.get(label, 0.0)) for label in CLASS_ORDER},
        "generation_parameters": GENERATION_PARAMS,
        "versions": {
            "python": platform.python_version(),
            "sklearn": sklearn.__version__,
            "pandas": pd.__version__,
            "numpy": np.__version__,
        },
    }


def _cv_results(tuned: dict[str, TuningResult]) -> dict[str, dict]:
    return {
        name: {key: value for key, value in vars(result).items() if key != "estimator"}
        for name, result in tuned.items()
    }


def _model_stages(
    run: _Run, fast: bool, scaling: bool, n_jobs: int, log: Callable[[str], None]
) -> tuple[dict, dict]:
    """Every stage that needs models; returns the result sections and the fitted pipelines."""
    log("Tuning the models")
    tuned = _tune(run, fast, n_jobs)
    models = {name: result.estimator for name, result in tuned.items()}
    log("Measuring time and space")
    measurements = _measure(run, models)
    log("Evaluating on the test set")
    metrics, best = _evaluate(run, models, measurements)
    ablation, importance = _analyze_features(run, tuned, best)
    if scaling:
        log("Running the scaling experiment")
    sections = {
        "cv": _cv_results(tuned),
        "test": metrics,
        "best_model": best,
        "ablation": ablation,
        "feature_importance": importance,
        "complexity": measurements,
        "scaling": _scale(run, models, fast) if scaling else {"sizes": []},
    }
    return sections, models


def _check_run(run: _Run, sections: dict, best: object, path: Path) -> RunReport:
    """Run the sanity checks on the saved results."""
    context = CheckContext(
        clean=run.clean,
        x_train=run.x_train,
        x_test=run.x_test,
        y_train=run.y_train,
        y_test=run.y_test,
        best_pipeline=best,
        best_model=sections["best_model"],
        metrics=sections["test"],
        rejected_inputs=rejected_demo_inputs(best),
        results_path=path,
    )
    results = json.loads(path.read_text(encoding="utf-8"))
    return RunReport(results, run_sanity_checks(context), context.rejected_inputs)


def run_pipeline(
    output_dir: Path | str = OUTPUT_DIR,
    data_dir: Path | str = DEFAULT_DATA_PATH.parent,
    fast: bool = False,
    scaling: bool = True,
    n_jobs: int = -1,
    log: Callable[[str], None] = lambda message: None,
) -> RunReport:
    """Run the whole project once.

    Args:
        output_dir: receives figures/, tables/ and results.json.
        data_dir: holds the dataset workbook, which is generated if it does not exist.
        fast: use the reduced grids and the smaller scaling sizes.
        scaling: run the scaling experiment.
        n_jobs: parallel jobs of the grid search.
        log: receives one message per stage.

    Raises:
        ValueError: if the dataset workbook is invalid.
        OSError: if a file cannot be read or written.
        SanityCheckError: if a finished run fails a check.
    """
    output_dir = Path(output_dir)
    log("Preparing the data")
    run = _prepare_data(output_dir, Path(data_dir))
    _explore(run)
    sections, models = _model_stages(run, fast, scaling, n_jobs, log)
    best = models[sections["best_model"]]
    demo = demo_predictions(best)
    run.write_table(pd.json_normalize(demo), "demo_predictions")
    results = {
        "meta": _metadata(run, fast),
        "cleaning": run.cleaning,
        **sections,
        "demo_predictions": demo,
    }
    path = output_dir / RESULTS_FILE
    path.write_text(json.dumps(results, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return _check_run(run, sections, best, path)
