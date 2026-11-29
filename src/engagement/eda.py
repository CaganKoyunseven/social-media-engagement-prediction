"""Exploratory data analysis: a column summary and six figures."""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.axes import Axes
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.figure import Figure
from matplotlib.ticker import PercentFormatter

from engagement.config import (
    ALLOWED_VALUES,
    CLASS_COLORS,
    CLASS_ORDER,
    FIGURE_DPI,
    FIGURES_DIR,
    GRID_COLOR,
    HOURS_PER_DAY,
    LABEL_COLUMN,
    LOW_MEDIUM_THRESHOLD,
    MEDIUM_HIGH_THRESHOLD,
    PRIMARY_COLOR,
    SEQUENTIAL_COLORS,
    SURFACE_COLOR,
)


def finalize_figure(fig: Figure, path: Path | str) -> Path:
    """Save a figure, show it when running in a notebook kernel, then close it."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=FIGURE_DPI)
    ipython = sys.modules.get("IPython")
    shell = ipython.get_ipython() if ipython else None
    if hasattr(shell, "kernel"):
        plt.show()
    plt.close(fig)
    return path


def require_columns(df: pd.DataFrame, columns: list[str]) -> None:
    """Check the input of a plotting function.

    Raises:
        ValueError: if any of the columns is missing.
    """
    missing = [name for name in columns if name not in df.columns]
    if missing:
        raise ValueError(f"data is missing columns: {', '.join(missing)}")


def new_figure(
    title: str, xlabel: str, ylabel: str, size: tuple[float, float] = (8, 4.5)
) -> tuple[Figure, Axes]:
    """Create a titled and labeled figure in the common project style."""
    fig, ax = plt.subplots(figsize=size)
    ax.set_title(title, loc="left")
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_axisbelow(True)
    ax.grid(color=GRID_COLOR, linewidth=0.8)
    return fig, ax


def summarize_raw(df: pd.DataFrame) -> pd.DataFrame:
    """Per-column type, missing values, distinct values and numeric range."""
    numeric = df.select_dtypes("number")
    return pd.DataFrame(
        {
            "dtype": df.dtypes.astype(str),
            "missing": df.isna().sum(),
            "missing_pct": (100 * df.isna().mean()).round(2),
            "unique": df.nunique(),
            "min": numeric.min().reindex(df.columns),
            "max": numeric.max().reindex(df.columns),
        }
    )


def plot_class_distribution(
    df: pd.DataFrame, path: Path | str = FIGURES_DIR / "class_distribution.png"
) -> Path:
    """Bar chart of the number of posts per engagement level."""
    require_columns(df, [LABEL_COLUMN])
    counts = df[LABEL_COLUMN].value_counts().reindex(CLASS_ORDER, fill_value=0)
    fig, ax = new_figure("Posts per engagement level", "Engagement level", "Posts", (6, 4))
    bars = ax.bar(CLASS_ORDER, counts, width=0.6, color=list(CLASS_COLORS.values()))
    total = max(counts.sum(), 1)
    ax.bar_label(bars, labels=[f"{n} ({n / total:.1%})" for n in counts], padding=2)
    ax.margins(y=0.1)
    ax.grid(axis="x", visible=False)
    return finalize_figure(fig, path)


def plot_missing_values(
    df: pd.DataFrame, path: Path | str = FIGURES_DIR / "missing_values.png"
) -> Path:
    """Horizontal bar chart of the share of missing values in each raw column."""
    shares = df.isna().mean().sort_values()
    shares = shares[shares > 0]
    fig, ax = new_figure("Missing values in the raw data", "Share of rows", "Column")
    bars = ax.barh(shares.index, shares, height=0.6, color=PRIMARY_COLOR)
    ax.bar_label(bars, labels=[f"{share:.1%}" for share in shares], padding=3)
    ax.xaxis.set_major_formatter(PercentFormatter(1.0, decimals=1))
    ax.margins(x=0.1)
    ax.grid(axis="y", visible=False)
    return finalize_figure(fig, path)


def _level_shares(df: pd.DataFrame, by: pd.Series) -> pd.DataFrame:
    """Share of each engagement level within every group of `by`."""
    table = pd.crosstab(by, df[LABEL_COLUMN], normalize="index")
    return table.reindex(columns=CLASS_ORDER, fill_value=0.0)


def _plot_stacked_shares(shares: pd.DataFrame, ax: Axes) -> None:
    """Draw one 100% stacked bar per row of a share table, with a legend."""
    positions = np.arange(len(shares))
    bottom = np.zeros(len(shares))
    for label in CLASS_ORDER:
        ax.bar(
            positions, shares[label], bottom=bottom, width=0.7, label=label,
            color=CLASS_COLORS[label], edgecolor=SURFACE_COLOR, linewidth=1.0,
        )
        bottom += shares[label].to_numpy()
    ax.set_xticks(positions, shares.index)
    ax.set_ylim(0, 1)
    ax.yaxis.set_major_formatter(PercentFormatter(1.0))
    ax.grid(axis="x", visible=False)
    ax.legend(title="Level", loc="upper left", bbox_to_anchor=(1.01, 1), frameon=False)


def plot_engagement_by_content_type(
    df: pd.DataFrame, path: Path | str = FIGURES_DIR / "engagement_by_content_type.png"
) -> Path:
    """Engagement level mix of each content type (cleaned data)."""
    require_columns(df, ["content_type", LABEL_COLUMN])
    shares = _level_shares(df, df["content_type"])
    order = [name for name in ALLOWED_VALUES["content_type"] if name in shares.index]
    fig, ax = new_figure(
        "Engagement level by content type", "Content type", "Share of posts"
    )
    _plot_stacked_shares(shares.loc[order], ax)
    return finalize_figure(fig, path)


def plot_engagement_by_hour(
    df: pd.DataFrame, path: Path | str = FIGURES_DIR / "engagement_by_hour.png"
) -> Path:
    """Engagement level mix of each posting hour (cleaned data)."""
    require_columns(df, ["post_hour", LABEL_COLUMN])
    known = df.dropna(subset=["post_hour"])
    shares = _level_shares(known, known["post_hour"].astype(int))
    shares = shares.reindex(range(HOURS_PER_DAY), fill_value=0.0)
    fig, ax = new_figure(
        "Engagement level by posting hour", "Hour of day", "Share of posts", (10, 4.5)
    )
    _plot_stacked_shares(shares, ax)
    return finalize_figure(fig, path)


def plot_followers_vs_rate(
    df: pd.DataFrame, path: Path | str = FIGURES_DIR / "followers_vs_rate.png"
) -> Path:
    """Log-log scatter of follower count against engagement rate (raw data)."""
    columns = ["follower_count", "engagement_rate", LABEL_COLUMN]
    require_columns(df, columns)
    points = df.drop_duplicates()[columns].dropna()
    points = points[(points["follower_count"] > 0) & (points["engagement_rate"] > 0)]
    fig, ax = new_figure(
        "Engagement rate against account size",
        "Followers (log scale)",
        "Engagement rate in % (log scale)",
        (8, 5),
    )
    for label in CLASS_ORDER:
        group = points[points[LABEL_COLUMN] == label]
        ax.scatter(
            group["follower_count"], group["engagement_rate"], s=14, label=label,
            color=CLASS_COLORS[label], edgecolors=SURFACE_COLOR, linewidths=0.3,
        )
    for threshold in (LOW_MEDIUM_THRESHOLD, MEDIUM_HIGH_THRESHOLD):
        ax.axhline(threshold, color="#666666", linewidth=0.8)
        ax.annotate(
            f"{threshold}%", (1.0, threshold), xycoords=("axes fraction", "data"),
            xytext=(3, 0), textcoords="offset points", va="center", fontsize=8,
        )
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.legend(title="Level", loc="lower left", frameon=False, markerscale=1.5)
    return finalize_figure(fig, path)


def plot_category_content_heatmap(
    df: pd.DataFrame, path: Path | str = FIGURES_DIR / "category_content_heatmap.png"
) -> Path:
    """Share of High engagement posts for each account category and content type."""
    require_columns(df, ["account_category", "content_type", LABEL_COLUMN])
    high = df[LABEL_COLUMN] == CLASS_ORDER[-1]
    table = high.astype(float).groupby([df["account_category"], df["content_type"]]).mean()
    table = table.unstack().reindex(
        index=ALLOWED_VALUES["account_category"], columns=ALLOWED_VALUES["content_type"]
    )
    fig, ax = new_figure(
        "Share of High engagement posts", "Content type", "Account category", (7.5, 5)
    )
    ax.grid(visible=False)
    sns.heatmap(
        table.astype(float), annot=True, fmt=".0%", vmin=0, linewidths=2,
        linecolor=SURFACE_COLOR, ax=ax,
        cmap=LinearSegmentedColormap.from_list("blues", SEQUENTIAL_COLORS),
        cbar_kws={"label": "Share of posts", "format": PercentFormatter(1.0)},
    )
    ax.set(xlabel="Content type", ylabel="Account category")  # seaborn overwrites them
    return finalize_figure(fig, path)
