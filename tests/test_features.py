"""Tests for the train/test split and the preprocessing pipeline."""

import numpy as np
import pytest
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler, StandardScaler

from engagement.cleaning import clean_dataset
from engagement.config import (
    CLASS_ORDER,
    FEATURE_SETS,
    LABEL_COLUMN,
    SCALER_PARAM,
    SEED,
    TEST_SIZE,
)
from engagement.data import generate_dataset
from engagement.features import build_preprocessor, hour_to_cyclical, make_scaler, split_data

FULL_FEATURES = 22
BASE_FEATURES = 7


@pytest.fixture(scope="module")
def prepared():
    clean, _ = clean_dataset(generate_dataset(400, SEED))
    return split_data(clean)


def test_hour_is_encoded_on_the_circle():
    encoded = hour_to_cyclical(np.array([[0.0], [6.0], [12.0], [24.0]]))
    np.testing.assert_allclose(encoded, [[0, 1], [1, 0], [0, -1], [0, 1]], atol=1e-12)


def test_split_is_stratified_disjoint_and_reproducible(prepared):
    x_train, x_test, y_train, y_test = prepared
    total = len(x_train) + len(x_test)
    assert len(x_test) == pytest.approx(TEST_SIZE * total, abs=1)
    assert not set(x_train.index) & set(x_test.index)
    assert list(x_train.columns) == FEATURE_SETS["full"]
    assert LABEL_COLUMN not in x_train.columns
    for label in CLASS_ORDER:
        assert (y_train == label).mean() == pytest.approx((y_test == label).mean(), abs=0.01)


def test_split_is_the_same_every_time(dirty_df):
    clean, _ = clean_dataset(dirty_df)
    assert list(split_data(clean)[1].index) == list(split_data(clean)[1].index)


def test_split_rejects_missing_columns(dirty_df):
    clean, _ = clean_dataset(dirty_df)
    with pytest.raises(ValueError, match="post_hour"):
        split_data(clean.drop(columns="post_hour"))


@pytest.mark.parametrize("scaler", ["standard", "minmax"])
def test_full_preprocessor_outputs_22_features_without_nan(prepared, scaler):
    x_train, x_test, _, _ = prepared
    assert x_train.isna().any().any()
    preprocessor = build_preprocessor("full", scaler)
    for matrix in (preprocessor.fit_transform(x_train), preprocessor.transform(x_test)):
        assert matrix.shape[1] == FULL_FEATURES
        assert matrix.dtype == np.float64
        assert np.isfinite(matrix).all()
    names = list(preprocessor.get_feature_names_out())
    assert names[:5] == [
        "hour_sin", "hour_cos", "follower_count", "hashtag_count", "caption_length",
    ]
    assert len(names) == len(set(names)) == FULL_FEATURES


def test_base_preprocessor_uses_only_the_given_features(prepared):
    x_train = prepared[0]
    preprocessor = build_preprocessor("base")
    matrix = preprocessor.fit_transform(x_train)
    assert matrix.shape == (len(x_train), BASE_FEATURES)
    names = preprocessor.get_feature_names_out()
    assert not any(name.startswith(("hashtag", "caption", "day", "account")) for name in names)


def test_statistics_come_from_the_training_data_only(prepared):
    x_train, x_test, _, _ = prepared
    preprocessor = build_preprocessor("full", "standard").fit(x_train)
    train = preprocessor.transform(x_train)
    np.testing.assert_allclose(train[:, 2:5].mean(axis=0), 0, atol=1e-9)
    np.testing.assert_allclose(train[:, 2:5].std(axis=0), 1, atol=1e-9)
    shifted = x_test.assign(follower_count=x_test["follower_count"] * 1000)
    assert preprocessor.transform(shifted)[:, 2].mean() > 3
    np.testing.assert_allclose(preprocessor.transform(x_train), train)


def test_follower_count_is_log_transformed(prepared):
    x_train = prepared[0]
    matrix = build_preprocessor("full", "minmax").fit_transform(x_train)
    followers = x_train["follower_count"].fillna(x_train["follower_count"].median())
    logs = np.log10(followers)
    expected = (logs - logs.min()) / (logs.max() - logs.min())
    np.testing.assert_allclose(matrix[:, 2], expected)


def test_unknown_category_is_encoded_as_zeros(prepared):
    x_train, x_test, _, _ = prepared
    preprocessor = build_preprocessor().fit(x_train)
    row = x_test.iloc[[0]].assign(content_type="Podcast")
    names = preprocessor.get_feature_names_out()
    columns = [i for i, name in enumerate(names) if name.startswith("content_type_")]
    assert preprocessor.transform(row)[0, columns].sum() == 0


def test_scaler_is_a_single_pipeline_parameter():
    pipeline = Pipeline([("preprocess", build_preprocessor())])
    assert isinstance(pipeline.get_params()[SCALER_PARAM], StandardScaler)
    pipeline.set_params(**{SCALER_PARAM: make_scaler("minmax")})
    assert isinstance(pipeline.get_params()[SCALER_PARAM], MinMaxScaler)


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [({"feature_set": "tiny"}, "feature_set"), ({"scaler": "robust"}, "scaler")],
)
def test_preprocessor_rejects_unknown_options(kwargs, message):
    with pytest.raises(ValueError, match=message):
        build_preprocessor(**kwargs)
