"""Tests for the exploratory tables and figures."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

from engagement.cleaning import clean_dataset
from engagement.config import COLUMNS, FIGURE_DPI
from engagement.eda import (
    finalize_figure,
    plot_category_content_heatmap,
    plot_class_distribution,
    plot_engagement_by_content_type,
    plot_engagement_by_hour,
    plot_followers_vs_rate,
    plot_missing_values,
    summarize_raw,
)


@pytest.fixture(scope="module")
def clean(dirty_df):
    return clean_dataset(dirty_df)[0]


def test_summary_reports_every_raw_column(dirty_df):
    summary = summarize_raw(dirty_df)
    assert list(summary.index) == COLUMNS
    followers = summary.loc["follower_count"]
    assert followers["missing"] == dirty_df["follower_count"].isna().sum()
    assert followers["missing_pct"] == pytest.approx(
        100 * dirty_df["follower_count"].isna().mean(), abs=0.005
    )
    assert followers["unique"] == dirty_df["follower_count"].nunique()
    assert followers["max"] == dirty_df["follower_count"].max()
    assert np.isnan(summary.loc["content_type", "max"])


@pytest.mark.parametrize(
    "plot", [plot_missing_values, plot_followers_vs_rate], ids=lambda f: f.__name__
)
def test_raw_data_figures_are_saved_and_closed(plot, dirty_df, tmp_path):
    path = plot(dirty_df, tmp_path / "figures" / "figure.png")
    assert path.stat().st_size > 1000
    assert not plt.get_fignums()


@pytest.mark.parametrize(
    "plot",
    [
        plot_class_distribution,
        plot_engagement_by_content_type,
        plot_engagement_by_hour,
        plot_category_content_heatmap,
    ],
    ids=lambda f: f.__name__,
)
def test_clean_data_figures_are_saved_and_closed(plot, clean, tmp_path):
    path = plot(clean, tmp_path / "figure.png")
    assert path.stat().st_size > 1000
    assert not plt.get_fignums()


def test_figures_cope_with_a_missing_class(clean, tmp_path):
    only_low = clean[clean["engagement_level"] == "Low"]
    assert plot_engagement_by_content_type(only_low, tmp_path / "a.png").is_file()
    assert plot_category_content_heatmap(only_low.head(3), tmp_path / "b.png").is_file()


def test_finalize_figure_saves_at_the_configured_resolution(tmp_path):
    figure = plt.figure(figsize=(2, 1))
    path = finalize_figure(figure, tmp_path / "plain.png")
    assert plt.imread(path).shape[:2] == (FIGURE_DPI, 2 * FIGURE_DPI)
    assert not plt.get_fignums()


@pytest.mark.parametrize("plot", [plot_followers_vs_rate, plot_engagement_by_hour])
def test_figures_reject_missing_columns(plot, tmp_path):
    with pytest.raises(ValueError, match="missing columns"):
        plot(pd.DataFrame({"a": [1]}), tmp_path / "x.png")


@pytest.fixture
def drawn(monkeypatch, tmp_path):
    """Keep the figure open after saving so that its axes can be inspected."""
    monkeypatch.setattr(plt, "close", lambda figure: None)
    yield tmp_path / "figure.png"
    monkeypatch.undo()
    plt.close("all")


def test_heatmap_axes_have_readable_labels(clean, drawn):
    plot_category_content_heatmap(clean, drawn)
    axes = plt.gcf().axes[0]
    assert axes.get_xlabel() == "Content type"
    assert axes.get_ylabel() == "Account category"


def test_missing_value_ticks_use_one_decimal(dirty_df, drawn):
    plot_missing_values(dirty_df, drawn)
    plt.gcf().canvas.draw()
    labels = [tick.get_text() for tick in plt.gcf().axes[0].get_xticklabels()]
    assert all(len(label.rstrip("%").partition(".")[2]) == 1 for label in labels)


def test_missing_value_figure_handles_complete_data(clean_df, tmp_path):
    assert plot_missing_values(clean_df, tmp_path / "none.png").is_file()
    assert not plt.get_fignums()
