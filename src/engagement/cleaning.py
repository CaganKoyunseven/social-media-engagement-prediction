"""Cleaning of the raw dataset: duplicates, labels, categories, times and invalid values."""

import re

import numpy as np
import pandas as pd

from engagement.config import (
    CATEGORY_MAPPINGS,
    CLASS_ORDER,
    CLEAN_COLUMNS,
    HOURS_PER_DAY,
    LABEL_COLUMN,
    MAX_CAPTION_LENGTH,
    MAX_HASHTAGS,
    MIN_FOLLOWERS,
    NUMERIC_COLUMNS,
    TIME_PATTERN,
)
from engagement.data import validate_schema


def normalize_category(value: object, mapping: dict[str, str]) -> str | float:
    """Return the canonical spelling of a category, or NaN if it is unknown."""
    if not isinstance(value, str):
        return np.nan
    return mapping.get(value.strip().lower(), np.nan)


def parse_time(value: object) -> float:
    """Convert "HH:MM", "H:MM" or "HH.MM" to a fractional hour; NaN if invalid."""
    if not isinstance(value, str):
        return np.nan
    match = re.fullmatch(TIME_PATTERN, value.strip(), re.ASCII)
    if match is None:
        return np.nan
    hour, minute = int(match.group(1)), int(match.group(2))
    if hour >= HOURS_PER_DAY or minute >= 60:
        return np.nan
    return hour + minute / 60


def _count_lost(raw: pd.Series, cleaned: pd.Series) -> int:
    """Number of values that were present but turned out to be invalid."""
    return int((raw.notna() & cleaned.isna()).sum())


def _clean_categories(raw: pd.DataFrame, clean: pd.DataFrame, summary: dict) -> None:
    for column, mapping in CATEGORY_MAPPINGS.items():
        clean[column] = raw[column].map(lambda value, m=mapping: normalize_category(value, m))
        changed = clean[column].notna() & (raw[column] != clean[column])
        summary["categories_normalized"][column] = int(changed.sum())
        summary["invalid_values"][column] = _count_lost(raw[column], clean[column])


def _clean_numbers(raw: pd.DataFrame, clean: pd.DataFrame, summary: dict) -> None:
    """Set impossible numbers to NaN and clip over-long captions to the platform limit."""
    numbers = {name: pd.to_numeric(raw[name], errors="coerce") for name in NUMERIC_COLUMNS}
    followers = numbers["follower_count"]
    hashtags = numbers["hashtag_count"]
    captions = numbers["caption_length"]
    clean["follower_count"] = followers.where(followers >= MIN_FOLLOWERS)
    clean["hashtag_count"] = hashtags.where(hashtags.between(0, MAX_HASHTAGS))
    summary["captions_clipped"] = int((captions > MAX_CAPTION_LENGTH).sum())
    clean["caption_length"] = captions.where(captions >= 0).clip(upper=MAX_CAPTION_LENGTH)
    for name in NUMERIC_COLUMNS:
        clean[name] = clean[name].astype(float)
        summary["invalid_values"][name] = _count_lost(raw[name], clean[name])


def _drop_unusable_rows(df: pd.DataFrame, summary: dict) -> pd.DataFrame:
    """Remove exact duplicates and rows without a valid label."""
    unique = df.drop_duplicates()
    labeled = unique[unique[LABEL_COLUMN].isin(CLASS_ORDER)]
    summary["duplicates_removed"] = len(df) - len(unique)
    summary["missing_label_dropped"] = len(unique) - len(labeled)
    summary["rows_after"] = len(labeled)
    return labeled.reset_index(drop=True)


def _missing_counts(df: pd.DataFrame) -> dict[str, int]:
    return {name: int(count) for name, count in df.isna().sum().items()}


def clean_dataset(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Clean a raw dataset without filling in missing values (the model pipeline does that).

    Returns the model-ready columns (leakage and ID columns removed) and a summary
    of everything that was changed. The input is not modified.

    Raises:
        ValueError: if columns are missing or the frame is empty.
    """
    validate_schema(df)
    summary: dict = {
        "rows_before": len(df),
        "missing_before": _missing_counts(df),
        "categories_normalized": {},
        "invalid_values": {},
    }
    raw = _drop_unusable_rows(df, summary)
    clean = pd.DataFrame(index=raw.index)
    _clean_categories(raw, clean, summary)
    _clean_numbers(raw, clean, summary)
    clean["post_hour"] = raw["time_posted"].map(parse_time).astype(float)
    summary["invalid_values"]["time_posted"] = _count_lost(raw["time_posted"], clean["post_hour"])
    clean[LABEL_COLUMN] = raw[LABEL_COLUMN]
    clean = clean[CLEAN_COLUMNS]
    summary["missing_after_cleaning"] = _missing_counts(clean)
    return clean, summary


def cleaning_summary_table(summary: dict) -> pd.DataFrame:
    """Flatten a cleaning summary into (step, column, count) rows."""
    rows = []
    for step, value in summary.items():
        if isinstance(value, dict):
            rows += [(step, column, count) for column, count in value.items()]
        else:
            rows.append((step, "", value))
    return pd.DataFrame(rows, columns=["step", "column", "count"])
