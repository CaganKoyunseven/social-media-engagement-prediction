"""Tests for category normalization, time parsing and dataset cleaning."""

import numpy as np
import pandas as pd
import pytest
from pandas.testing import assert_frame_equal

from engagement.cleaning import (
    clean_dataset,
    cleaning_summary_table,
    normalize_category,
    parse_time,
)
from engagement.config import (
    ALLOWED_VALUES,
    CATEGORY_MAPPINGS,
    CLASS_ORDER,
    CLEAN_COLUMNS,
    GENERATION_PARAMS,
    ID_COLUMN,
    LABEL_COLUMN,
    OUTCOME_COLUMNS,
)
from engagement.data import load_dataset, save_dataset_to_excel

NOISE = GENERATION_PARAMS["noise"]
SMALL_N = 400


def raw_rows(*overrides: dict) -> pd.DataFrame:
    """Build raw rows from a valid template, one row per override dict."""
    template = {
        "content_type": "Image",
        "time_posted": "12:30",
        "follower_count": 1000.0,
        "day_of_week": "Monday",
        "hashtag_count": 5.0,
        "caption_length": 120.0,
        "account_category": "Food",
        "likes": 10,
        "comments": 1,
        "shares": 1,
        "engagement_rate": 1.5,
        "engagement_level": "Low",
    }
    rows = [{ID_COLUMN: f"P{i:05d}", **template, **change} for i, change in enumerate(overrides, 1)]
    return pd.DataFrame(rows)


@pytest.mark.parametrize(
    ("text", "hour"),
    [("00:00", 0.0), ("12:30", 12.5), ("9:15", 9.25), ("09.45", 9.75), (" 23:00 ", 23.0)],
)
def test_parse_time_accepts_supported_formats(text, hour):
    assert parse_time(text) == pytest.approx(hour)


@pytest.mark.parametrize(
    "value", ["25:70", "abc", "24:00", "12:60", "12", "12:5", "", None, np.nan, 12]
)
def test_parse_time_returns_nan_for_invalid_values(value):
    assert np.isnan(parse_time(value))


@pytest.mark.parametrize(
    ("column", "value", "expected"),
    [
        ("content_type", " VIDEO ", "Video"),
        ("content_type", "Reel", "Video"),
        ("content_type", "Photo", "Image"),
        ("content_type", "carousel", "Carousel"),
        ("content_type", "TEXT", "Text"),
        ("day_of_week", "Sat", "Saturday"),
        ("day_of_week", " monday ", "Monday"),
        ("account_category", " fitness", "Fitness"),
    ],
)
def test_normalize_category_maps_variants(column, value, expected):
    assert normalize_category(value, CATEGORY_MAPPINGS[column]) == expected


@pytest.mark.parametrize("value", ["Podcast", "", None, np.nan, 3])
def test_normalize_category_returns_nan_for_unknown_values(value):
    assert pd.isna(normalize_category(value, CATEGORY_MAPPINGS["content_type"]))


def test_duplicates_and_unlabeled_rows_are_removed():
    df = raw_rows({}, {"engagement_level": np.nan}, {"engagement_level": "High"})
    df = pd.concat([df, df.iloc[[0]]], ignore_index=True)
    clean, summary = clean_dataset(df)
    assert list(clean[LABEL_COLUMN]) == ["Low", "High"]
    assert summary["rows_before"] == 4
    assert summary["rows_after"] == 2
    assert summary["duplicates_removed"] == 1
    assert summary["missing_label_dropped"] == 1


def test_leakage_and_id_columns_are_dropped():
    clean, _ = clean_dataset(raw_rows({}))
    assert list(clean.columns) == CLEAN_COLUMNS
    assert not set(clean.columns) & {ID_COLUMN, "time_posted", *OUTCOME_COLUMNS}


def test_invalid_numbers_become_missing_and_long_captions_are_clipped():
    df = raw_rows(
        {"hashtag_count": -1.0, "caption_length": 2500.0, "follower_count": 0.0},
        {"hashtag_count": 45.0, "caption_length": -5.0, "follower_count": 7_000_000.0},
        {"hashtag_count": 30.0, "caption_length": "many"},
    )
    clean, summary = clean_dataset(df)
    assert clean["hashtag_count"].isna().tolist() == [True, True, False]
    assert clean["caption_length"].iloc[0] == 2200
    assert clean["caption_length"].isna().tolist() == [False, True, True]
    assert clean["follower_count"].isna().tolist() == [True, False, False]
    assert clean["follower_count"].iloc[1] == 7_000_000
    assert summary["invalid_values"] == {
        "time_posted": 0,
        "follower_count": 1,
        "hashtag_count": 2,
        "caption_length": 2,
        "content_type": 0,
        "day_of_week": 0,
        "account_category": 0,
    }
    assert summary["captions_clipped"] == 1


def test_summary_counts_fixes_and_missing_values():
    df = raw_rows(
        {"content_type": "video", "time_posted": "25:70"},
        {"content_type": "Podcast", "day_of_week": "Sun", "time_posted": np.nan},
    )
    clean, summary = clean_dataset(df)
    assert clean["content_type"].iloc[0] == "Video"
    assert summary["categories_normalized"] == {
        "content_type": 1,
        "day_of_week": 1,
        "account_category": 0,
    }
    assert summary["invalid_values"]["content_type"] == 1
    assert summary["invalid_values"]["time_posted"] == 1
    assert summary["missing_before"]["time_posted"] == 1
    assert summary["missing_after_cleaning"]["post_hour"] == 2
    assert summary["missing_after_cleaning"]["content_type"] == 1


def test_cleaning_does_not_modify_the_input(dirty_df):
    original = dirty_df.copy()
    clean_dataset(dirty_df)
    assert_frame_equal(dirty_df, original)


def test_dirty_dataset_is_fully_cleaned(dirty_df):
    clean, summary = clean_dataset(dirty_df)
    assert summary["duplicates_removed"] > 0
    assert summary["missing_label_dropped"] > 0
    n_outliers = round(NOISE["outlier_rows"] * SMALL_N)
    assert len(clean) == SMALL_N + n_outliers - NOISE["missing_labels"]
    assert set(clean[LABEL_COLUMN]) == set(CLASS_ORDER)
    for column, allowed in ALLOWED_VALUES.items():
        assert set(clean[column].dropna()) <= set(allowed)
    assert clean["post_hour"].dropna().between(0, 24, inclusive="left").all()
    assert clean["hashtag_count"].dropna().between(0, 30).all()
    assert clean["caption_length"].dropna().between(0, 2200).all()
    assert clean.index.equals(pd.RangeIndex(len(clean)))


def test_cleaning_works_after_an_excel_round_trip(dirty_df, tmp_path):
    path = tmp_path / "data.xlsx"
    save_dataset_to_excel(dirty_df, path)
    assert_frame_equal(
        clean_dataset(load_dataset(path))[0], clean_dataset(dirty_df)[0], check_dtype=False
    )


def test_cleaning_rejects_missing_columns():
    with pytest.raises(ValueError, match="follower_count"):
        clean_dataset(raw_rows({}).drop(columns="follower_count"))


def test_summary_table_lists_every_step_and_column():
    _, summary = clean_dataset(raw_rows({"content_type": "video"}, {}))
    table = cleaning_summary_table(summary)
    assert list(table.columns) == ["step", "column", "count"]
    rows = table.set_index(["step", "column"])["count"]
    assert rows[("rows_before", "")] == 2
    assert rows[("categories_normalized", "content_type")] == 1
    assert ("missing_after_cleaning", "post_hour") in rows.index
