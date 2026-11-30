"""Tests for input validation, single-post prediction and the demo posts."""

import numpy as np
import pytest

from engagement.cleaning import clean_dataset
from engagement.config import CLASS_ORDER, DEMO_POSTS, FEATURE_SETS, INVALID_DEMO_POSTS, SEED
from engagement.data import generate_dataset
from engagement.features import split_data
from engagement.models import get_model_configs, tune_models
from engagement.predict import (
    demo_predictions,
    predict_engagement,
    rejected_demo_inputs,
    validate_post,
)

POST = {
    "content_type": "Video",
    "time_posted": "20:30",
    "follower_count": 5200,
    "day_of_week": "Saturday",
    "hashtag_count": 9,
    "caption_length": 140,
    "account_category": "Entertainment",
}


@pytest.fixture(scope="module")
def models():
    clean, _ = clean_dataset(generate_dataset(400, SEED))
    x_train, _, y_train, _ = split_data(clean)
    configs = get_model_configs(fast=True)
    chosen = {name: configs[name] for name in ("Logistic Regression", "SVM")}
    return {
        name: result.estimator
        for name, result in tune_models(x_train, y_train, chosen, n_jobs=1).items()
    }


def test_valid_post_becomes_the_model_columns():
    row = validate_post(POST)
    assert list(row) == FEATURE_SETS["full"]
    assert row["post_hour"] == pytest.approx(20.5)
    assert row["follower_count"] == 5200


@pytest.mark.parametrize("value", [0, 23, np.int64(8)])
def test_hour_may_be_given_as_an_integer(value):
    assert validate_post({**POST, "time_posted": value})["post_hour"] == float(value)


def test_category_spelling_is_normalized():
    row = validate_post({**POST, "content_type": " reel ", "day_of_week": "sat"})
    assert (row["content_type"], row["day_of_week"]) == ("Video", "Saturday")


def test_missing_keys_are_all_listed():
    post = {k: v for k, v in POST.items() if k not in ("content_type", "caption_length")}
    with pytest.raises(KeyError, match="content_type, caption_length"):
        validate_post(post)


def test_unexpected_keys_are_rejected():
    with pytest.raises(ValueError, match="unexpected field.*likes"):
        validate_post({**POST, "likes": 10})


@pytest.mark.parametrize("post", [None, "Video", [POST]])
def test_post_must_be_a_dictionary(post):
    with pytest.raises(ValueError, match="dictionary"):
        validate_post(post)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("content_type", "Hologram"),
        ("content_type", None),
        ("day_of_week", 3),
        ("account_category", "Cars"),
        ("time_posted", "25:70"),
        ("time_posted", 24),
        ("time_posted", -1),
        ("time_posted", 12.5),
        ("time_posted", True),
        ("follower_count", 0),
        ("follower_count", "many"),
        ("follower_count", float("nan")),
        ("hashtag_count", -1),
        ("hashtag_count", 31),
        ("hashtag_count", 2.5),
        ("caption_length", -5),
        ("caption_length", 2201),
        ("caption_length", True),
    ],
)
def test_invalid_values_are_rejected_by_field_name(field, value):
    with pytest.raises(ValueError, match=field):
        validate_post({**POST, field: value})


def test_validation_does_not_change_the_post():
    post = dict(POST)
    validate_post(post)
    assert post == POST


def test_prediction_with_probabilities(models):
    result = predict_engagement(models["Logistic Regression"], POST)
    assert result["engagement_level"] in CLASS_ORDER
    assert list(result["probabilities"]) == CLASS_ORDER
    assert sum(result["probabilities"].values()) == pytest.approx(1.0)
    best = max(result["probabilities"], key=result["probabilities"].get)
    assert best == result["engagement_level"]


def test_prediction_without_probabilities(models):
    result = predict_engagement(models["SVM"], POST)
    assert result["engagement_level"] in CLASS_ORDER
    assert result["probabilities"] is None


def test_prediction_validates_first(models):
    with pytest.raises(ValueError, match="hashtag_count"):
        predict_engagement(models["SVM"], {**POST, "hashtag_count": 99})


def test_five_demo_posts_are_predicted(models):
    rows = demo_predictions(models["SVM"])
    assert len(DEMO_POSTS) == len(rows) == 5
    for row, post in zip(rows, DEMO_POSTS, strict=True):
        assert row == {**post, **predict_engagement(models["SVM"], post)}


def test_four_invalid_demo_inputs_are_rejected_with_a_message(models):
    rejected = rejected_demo_inputs(models["SVM"])
    assert len(INVALID_DEMO_POSTS) == len(rejected) == 4
    assert all(row["rejected"] and row["message"] for row in rejected)
    assert {row["error"] for row in rejected} == {"KeyError", "ValueError"}


def test_an_accepted_demo_input_is_reported(models):
    rows = rejected_demo_inputs(models["SVM"], [("actually fine", POST)])
    assert rows == [{"case": "actually fine", "rejected": False, "error": "", "message": ""}]
