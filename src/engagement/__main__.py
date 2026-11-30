"""Command line entry point: python -m engagement."""

import argparse
import sys
from pathlib import Path

import matplotlib
import pandas as pd

from engagement.checks import SanityCheckError
from engagement.config import DEFAULT_DATA_PATH, OUTPUT_DIR, RESULTS_FILE
from engagement.pipeline import RunReport, run_pipeline


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="engagement",
        description="Train and compare models that predict social media engagement levels.",
    )
    parser.add_argument("--fast", action="store_true", help="smaller grids and scaling sizes")
    parser.add_argument("--no-scaling", action="store_true", help="skip the scaling experiment")
    parser.add_argument(
        "--output-dir", type=Path, default=OUTPUT_DIR, help="folder for figures and results"
    )
    parser.add_argument(
        "--data-dir", type=Path, default=DEFAULT_DATA_PATH.parent,
        help="folder of the dataset workbook",
    )
    return parser


def _shown(path: Path) -> str:
    """A path that is safe to print: absolute paths are reduced to their last part."""
    return path.name if path.is_absolute() else path.as_posix()


def _print_summary(report: RunReport, output_dir: Path) -> None:
    results = report.results
    meta = results["meta"]
    print(
        f"\n{meta['n_raw']} raw rows, {meta['n_clean']} after cleaning "
        f"({meta['n_train']} train / {meta['n_test']} test)\n"
    )
    scores = pd.DataFrame(results["test"]).T[["accuracy", "f1_macro", "severe_error_rate"]]
    print(scores.astype(float).round(3).to_string())
    print(f"\nBest model: {results['best_model']}\n\nSample predictions:")
    demo = pd.DataFrame(results["demo_predictions"]).drop(columns="probabilities")
    print(demo.to_string(index=False))
    print("\nInvalid inputs:")
    for row in report.rejected_inputs:
        print(f"  {row['case']}: {row['error']}: {row['message']}")
    print()
    print("\n".join(report.checks))
    print(f"\nResults written to {_shown(output_dir / RESULTS_FILE)}")


def _describe(error: Exception) -> str:
    """Error message without the absolute path that operating system errors carry."""
    if isinstance(error, OSError) and error.strerror:
        name = f": {Path(error.filename).name}" if error.filename else ""
        return f"{error.strerror}{name}"
    return str(error)


def main(argv: list[str] | None = None) -> int:
    """Run the pipeline from the command line; returns the exit code."""
    args = _build_parser().parse_args(argv)
    matplotlib.use("Agg")  # figures are only saved, never shown in a window
    try:
        report = run_pipeline(
            args.output_dir, args.data_dir, fast=args.fast, scaling=not args.no_scaling,
            log=lambda message: print(f"{message}...", flush=True),
        )
    except (OSError, ValueError, SanityCheckError) as error:
        print(f"error: {_describe(error)}", file=sys.stderr)
        return 1
    _print_summary(report, args.output_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
