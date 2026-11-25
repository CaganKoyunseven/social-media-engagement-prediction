"""Tests for dataset generation, noise injection and Excel persistence."""

import zipfile

import numpy as np
import pandas as pd
import pytest
from openpyxl import load_workbook
from pandas.testing import assert_frame_equal

from engagement.config import (
    ALLOWED_VALUES,
    CLASS_ORDER,
    COLUMNS,
    COMMENT_WEIGHT,
    GENERATION_PARAMS,
    LOW_MEDIUM_THRESHOLD,
    MEDIUM_HIGH_THRESHOLD,
    N_POSTS,
    SEED,
    SHARE_WEIGHT,
)
from engagement.data import (
    assign_engagement_level,
    calibrate_thresholds,
    generate_dataset,
    load_dataset,
    load_or_generate_dataset,
    save_dataset_to_excel,
    validate_schema,
)

NOISE = GENERATION_PARAMS["noise"]
CELEBRITY_FOLLOWERS = 10 ** GENERATION_PARAMS["log10_followers"]["clip"][1]
ONE_POINT = 0.01
SMALL_N = 400


@pytest.fixture(scope="module")
def full_clean() -> pd.DataFrame:
    return generate_dataset(N_POSTS, SEED, inject_noise=False)


@pytest.fixture(scope="module")
def full_dirty() -> pd.DataFrame:
    return generate_dataset(N_POSTS, SEED)


def unique_rows(df: pd.DataFrame) -> pd.DataFrame:
    return df.drop_duplicates()


def base_rows(df: pd.DataFrame, n: int) -> pd.DataFrame:
    """Distinct rows that existed before outliers were appended."""
    rows = unique_rows(df)
    return rows[rows["post_id"].str[1:].astype(int) <= n]


def test_generation_is_deterministic(dirty_df):
    assert_frame_equal(dirty_df, generate_dataset(SMALL_N, SEED))


def test_other_seed_gives_other_data(clean_df):
    other = generate_dataset(len(clean_df), SEED + 1, inject_noise=False)
    assert not other.equals(clean_df)


def test_clean_schema_and_ranges(clean_df):
    assert list(clean_df.columns) == COLUMNS
    assert len(clean_df) == SMALL_N
    assert not clean_df.isna().any().any()
    assert clean_df["post_id"].is_unique
    assert clean_df["post_id"].iloc[0] == "P00001"
    for column, allowed in ALLOWED_VALUES.items():
        assert set(clean_df[column]) <= set(allowed)
    assert clean_df["time_posted"].str.fullmatch(r"([01]\d|2[0-3]):[0-5]\d").all()
    assert clean_df["follower_count"].ge(1).all()
    assert clean_df["hashtag_count"].between(0, 30).all()
    assert clean_df["caption_length"].between(0, 2200).all()
    for column in ("follower_count", "hashtag_count", "caption_length", "likes"):
        assert pd.api.types.is_integer_dtype(clean_df[column])


def test_rate_and_label_follow_formula(clean_df):
    weighted = (
        clean_df["likes"]
        + COMMENT_WEIGHT * clean_df["comments"]
        + SHARE_WEIGHT * clean_df["shares"]
    )
    expected = 100 * weighted / clean_df["follower_count"]
    np.testing.assert_allclose(clean_df["engagement_rate"], expected, atol=1e-4)
    labels = assign_engagement_level(clean_df["engagement_rate"])
    assert (labels == clean_df["engagement_level"]).all()


def test_label_boundaries():
    rates = pd.Series(
        [0.0, LOW_MEDIUM_THRESHOLD - 0.001, LOW_MEDIUM_THRESHOLD,
         MEDIUM_HIGH_THRESHOLD - 0.001, MEDIUM_HIGH_THRESHOLD]
    )
    assert list(assign_engagement_level(rates)) == ["Low", "Low", "Medium", "Medium", "High"]


def test_thresholds_match_calibration():
    assert calibrate_thresholds() == (LOW_MEDIUM_THRESHOLD, MEDIUM_HIGH_THRESHOLD)


def test_class_distribution_near_target(full_clean):
    shares = full_clean["engagement_level"].value_counts(normalize=True)
    for label, target in zip(CLASS_ORDER, (0.40, 0.35, 0.25), strict=True):
        assert shares[label] == pytest.approx(target, abs=0.03)


@pytest.mark.parametrize("n", [0, -5, 2.5, True])
def test_invalid_size_is_rejected(n):
    with pytest.raises(ValueError, match="n must be"):
        generate_dataset(n, SEED)


@pytest.mark.parametrize("n", [1, 3])
def test_tiny_sizes_work(n):
    assert len(generate_dataset(n, SEED)) >= n


def test_noise_keeps_clean_values(full_clean, full_dirty):
    base = base_rows(full_dirty, N_POSTS).sort_values("post_id").reset_index(drop=True)
    assert list(base["post_id"]) == list(full_clean["post_id"])
    for column in ("likes", "comments", "shares", "engagement_rate"):
        np.testing.assert_allclose(base[column], full_clean[column])
    for column in ("follower_count", "hashtag_count"):
        kept = base[column].notna() & ~base[column].isin([-1, 45])
        assert (base.loc[kept, column] == full_clean.loc[kept, column]).all()


@pytest.mark.parametrize("column", list(NOISE["missing"]))
def test_missing_value_amounts(full_dirty, column):
    base = base_rows(full_dirty, N_POSTS)
    rate = base[column].isna().mean()
    # invalid raw values stay present; they only become missing during cleaning
    assert rate == pytest.approx(NOISE["missing"][column], abs=ONE_POINT)


@pytest.mark.parametrize("column", list(NOISE["category_variants"]))
def test_inconsistent_category_amounts(full_dirty, column):
    values = base_rows(full_dirty, N_POSTS)[column].dropna()
    rate = (~values.isin(ALLOWED_VALUES[column])).mean()
    assert rate == pytest.approx(NOISE["category_variants"][column], abs=ONE_POINT)


def test_category_variants_keep_the_true_value(full_clean, full_dirty):
    base = base_rows(full_dirty, N_POSTS).set_index("post_id")
    truth = full_clean.set_index("post_id")["content_type"]
    aliases = {"video": "Video", "reel": "Video", "photo": "Image", "image": "Image",
               "carousel": "Carousel", "text": "Text"}
    present = base["content_type"].dropna()
    normalized = present.str.strip().str.lower().map(aliases)
    assert (normalized == truth.loc[present.index]).all()


def test_time_format_variant_amounts(full_dirty):
    times = base_rows(full_dirty, N_POSTS)["time_posted"].dropna()
    short = times.str.fullmatch(r"\d:\d\d").mean()
    dotted = times.str.fullmatch(r"\d\d\.\d\d").mean()
    invalid = times.isin(NOISE["invalid_times"]).mean()
    assert short == pytest.approx(NOISE["time_short_hour"], abs=ONE_POINT)
    assert dotted == pytest.approx(NOISE["time_dotted"], abs=ONE_POINT)
    assert 0 < invalid <= NOISE["time_invalid"] + ONE_POINT


def test_invalid_numeric_values(full_dirty):
    base = base_rows(full_dirty, N_POSTS)
    hashtags = base["hashtag_count"].isin(NOISE["invalid_hashtag_values"]).mean()
    captions = (base["caption_length"] == NOISE["invalid_caption_value"]).mean()
    assert 0 < hashtags <= NOISE["invalid_hashtag"] + ONE_POINT
    assert 0 < captions <= NOISE["invalid_caption"] + ONE_POINT


def test_outlier_rows_are_extra_and_consistent(full_dirty):
    rows = unique_rows(full_dirty)
    outliers = rows[rows["post_id"].str[1:].astype(int) > N_POSTS]
    assert len(outliers) == round(NOISE["outlier_rows"] * N_POSTS)
    assert outliers["follower_count"].gt(CELEBRITY_FOLLOWERS - 1).all()
    assert outliers["follower_count"].le(10**7.3 + 1).all()
    assert not outliers.isna().any().any()
    labels = assign_engagement_level(outliers["engagement_rate"])
    assert (labels == outliers["engagement_level"]).all()


def test_missing_labels_and_duplicates(full_dirty):
    rows = unique_rows(full_dirty)
    assert rows["engagement_level"].isna().sum() == NOISE["missing_labels"]
    duplicates = len(full_dirty) - len(rows)
    assert duplicates == round(NOISE["duplicate_rows"] * N_POSTS)
    assert rows["post_id"].is_unique


def test_rows_are_shuffled(full_dirty):
    assert not full_dirty["post_id"].is_monotonic_increasing


def test_excel_round_trip(tmp_path, dirty_df):
    path = tmp_path / "nested" / "data.xlsx"
    save_dataset_to_excel(dirty_df, path)
    assert_frame_equal(load_dataset(path), dirty_df, check_dtype=False)


def test_excel_sheets_and_formatting(tmp_path, dirty_df):
    path = tmp_path / "data.xlsx"
    save_dataset_to_excel(dirty_df, path, author="Some Student")
    book = load_workbook(path)
    assert book.sheetnames == [
        "dataset_raw", "data_dictionary", "label_rules", "generation_parameters"
    ]
    raw = book["dataset_raw"]
    assert raw.freeze_panes == "A2"
    assert raw["A1"].font.bold
    assert raw.column_dimensions["B"].width >= len("content_type")
    dictionary = [row[0] for row in book["data_dictionary"].iter_rows(values_only=True)]
    assert dictionary == ["column", *COLUMNS]
    rules = [c for row in book["label_rules"].iter_rows(values_only=True) for c in row]
    assert LOW_MEDIUM_THRESHOLD in rules and MEDIUM_HIGH_THRESHOLD in rules
    assert set(CLASS_ORDER) <= set(rules)
    parameters = {row[0] for row in book["generation_parameters"].iter_rows(values_only=True)}
    assert "noise.missing.content_type" in parameters
    assert "sigma" in parameters
    assert book.properties.creator == "Some Student"
    assert book.properties.lastModifiedBy == "Some Student"


def test_excel_has_no_tool_author_by_default(tmp_path, dirty_df):
    path = tmp_path / "data.xlsx"
    save_dataset_to_excel(dirty_df, path)
    assert not load_workbook(path).properties.creator


def test_excel_metadata_names_no_software_library(tmp_path, dirty_df):
    path = tmp_path / "data.xlsx"
    save_dataset_to_excel(dirty_df, path)
    with zipfile.ZipFile(path) as archive:
        assert archive.testzip() is None
        properties = archive.read("docProps/app.xml") + archive.read("docProps/core.xml")
    assert b"openpyxl" not in properties.lower()


def test_validate_schema_lists_missing_columns(clean_df):
    with pytest.raises(ValueError, match="likes.*shares"):
        validate_schema(clean_df.drop(columns=["likes", "shares"]))


def test_validate_schema_rejects_empty(clean_df):
    with pytest.raises(ValueError, match="no rows"):
        validate_schema(clean_df.iloc[0:0])


def test_load_missing_file_gives_guidance(tmp_path):
    with pytest.raises(FileNotFoundError, match="load_or_generate_dataset"):
        load_dataset(tmp_path / "absent.xlsx")


def test_load_corrupt_file(tmp_path):
    path = tmp_path / "bad.xlsx"
    path.write_text("not a workbook")
    with pytest.raises(ValueError, match="not a valid Excel"):
        load_dataset(path)


def test_load_or_generate(tmp_path):
    path = tmp_path / "data.xlsx"
    created = load_or_generate_dataset(path, n=50)
    assert path.exists()
    assert_frame_equal(load_or_generate_dataset(path, n=80), created)
    assert len(load_or_generate_dataset(path, regenerate=True, n=80)) > len(created)
