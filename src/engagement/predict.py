"""Input validation and engagement prediction for single posts."""

import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline

from engagement.cleaning import normalize_category, parse_time
from engagement.config import (
    CATEGORY_MAPPINGS,
    CLASS_ORDER,
    DEMO_POSTS,
    EXTRA_FEATURES,
    FEATURE_SETS,
    GIVEN_FEATURES,
    HOURS_PER_DAY,
    INVALID_DEMO_POSTS,
    MAX_CAPTION_LENGTH,
    MAX_HASHTAGS,
    MIN_FOLLOWERS,
)


def _require_fields(post: object) -> None:
    if not isinstance(post, dict):
        raise ValueError(f"post must be a dictionary, got {type(post).__name__}")
    expected = [*GIVEN_FEATURES, *EXTRA_FEATURES]
    missing = [name for name in expected if name not in post]
    if missing:
        raise KeyError(f"post is missing field(s): {', '.join(missing)}")
    unexpected = [str(name) for name in post if name not in expected]
    if unexpected:
        raise ValueError(f"post has unexpected field(s): {', '.join(unexpected)}")


def _is_integer(value: object) -> bool:
    return isinstance(value, (int, np.integer)) and not isinstance(value, bool)


def _check_category(name: str, value: object) -> str:
    mapping = CATEGORY_MAPPINGS[name]
    category = normalize_category(value, mapping)
    if not isinstance(category, str):
        allowed = ", ".join(dict.fromkeys(mapping.values()))
        raise ValueError(f"{name} must be one of {allowed}; got {value!r}")
    return category


def _check_count(name: str, value: object, low: int, high: int | None = None) -> int:
    if not _is_integer(value) or value < low or (high is not None and value > high):
        bounds = f"at least {low}" if high is None else f"between {low} and {high}"
        raise ValueError(f"{name} must be a whole number {bounds}; got {value!r}")
    return int(value)


def _check_hour(value: object) -> float:
    """Accept "HH:MM" text or a whole hour from 0 to 23."""
    if _is_integer(value) and 0 <= value < HOURS_PER_DAY:
        return float(value)
    hour = parse_time(value)
    if np.isnan(hour):
        raise ValueError(
            f'time_posted must be "HH:MM" or a whole hour from 0 to {HOURS_PER_DAY - 1}; '
            f"got {value!r}"
        )
    return hour


def validate_post(post: dict) -> dict:
    """Check one post and convert it into the columns the models expect.

    Args:
        post: the seven raw features. "time_posted" is "HH:MM" or an hour from 0 to 23.

    Raises:
        KeyError: if fields are missing.
        ValueError: if the post is not a dictionary, has unknown fields or a value is
            of the wrong type, out of range or not a known category.
    """
    _require_fields(post)
    row = {name: _check_category(name, post[name]) for name in CATEGORY_MAPPINGS}
    row["post_hour"] = _check_hour(post["time_posted"])
    row["follower_count"] = _check_count("follower_count", post["follower_count"], MIN_FOLLOWERS)
    row["hashtag_count"] = _check_count("hashtag_count", post["hashtag_count"], 0, MAX_HASHTAGS)
    row["caption_length"] = _check_count(
        "caption_length", post["caption_length"], 0, MAX_CAPTION_LENGTH
    )
    return {name: row[name] for name in FEATURE_SETS["full"]}


def predict_engagement(model: Pipeline, post: dict) -> dict:
    """Predict the engagement level of one post with a fitted pipeline.

    Returns:
        {"engagement_level": str, "probabilities": dict or None}; the probabilities are
        None for models that cannot estimate them.

    Raises:
        KeyError: if fields are missing.
        ValueError: if a value is invalid.
    """
    frame = pd.DataFrame([validate_post(post)])
    probabilities = None
    if hasattr(model, "predict_proba"):
        shares = model.predict_proba(frame)[0]
        by_class = dict(zip(model.classes_, shares, strict=True))
        probabilities = {
            str(label): float(by_class[label]) for label in CLASS_ORDER if label in by_class
        }
    return {"engagement_level": str(model.predict(frame)[0]), "probabilities": probabilities}


def demo_predictions(model: Pipeline, posts: list[dict] = DEMO_POSTS) -> list[dict]:
    """Each demo post together with its prediction."""
    return [{**post, **predict_engagement(model, post)} for post in posts]


def rejected_demo_inputs(
    model: Pipeline, cases: list[tuple[str, dict]] = INVALID_DEMO_POSTS
) -> list[dict]:
    """Try to predict invalid posts and report how each one was refused."""
    rows = []
    for case, post in cases:
        row = {"case": case, "rejected": False, "error": "", "message": ""}
        try:
            predict_engagement(model, post)
        except (KeyError, ValueError) as error:
            row.update(rejected=True, error=type(error).__name__, message=str(error.args[0]))
        rows.append(row)
    return rows
