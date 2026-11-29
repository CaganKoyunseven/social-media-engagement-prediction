"""Train/test split and the leakage-free preprocessing pipeline."""

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, MinMaxScaler, OneHotEncoder, StandardScaler

from engagement.config import (
    ALLOWED_VALUES,
    FEATURE_SETS,
    HOURS_PER_DAY,
    LABEL_COLUMN,
    NUMERIC_COLUMNS,
    SCALER_NAMES,
    SEED,
    TEST_SIZE,
)


def split_data(
    df: pd.DataFrame, test_size: float = TEST_SIZE, seed: int = SEED
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Stratified split of a cleaned dataset into X_train, X_test, y_train, y_test.

    Raises:
        ValueError: if a feature or the label column is missing.
    """
    features = FEATURE_SETS["full"]
    missing = [name for name in [*features, LABEL_COLUMN] if name not in df.columns]
    if missing:
        raise ValueError(f"cleaned dataset is missing columns: {', '.join(missing)}")
    return tuple(
        train_test_split(
            df[features],
            df[LABEL_COLUMN],
            test_size=test_size,
            stratify=df[LABEL_COLUMN],
            random_state=seed,
        )
    )


def hour_to_cyclical(hours: np.ndarray) -> np.ndarray:
    """Encode hours as sine and cosine so that 23:00 and 00:00 end up close together."""
    angle = 2 * np.pi * np.asarray(hours, dtype=float) / HOURS_PER_DAY
    return np.column_stack([np.sin(angle), np.cos(angle)])


def hour_feature_names(transformer: object, input_features: object) -> list[str]:
    """Output column names of the cyclical hour encoding."""
    return ["hour_sin", "hour_cos"]


def make_scaler(name: str) -> StandardScaler | MinMaxScaler:
    """Create the scaler for standardization ("standard") or normalization ("minmax").

    Raises:
        ValueError: if the name is unknown.
    """
    if name not in SCALER_NAMES:
        raise ValueError(f"unknown scaler {name!r}; expected one of {SCALER_NAMES}")
    return StandardScaler() if name == "standard" else MinMaxScaler()


def _hour_pipeline() -> Pipeline:
    encode = FunctionTransformer(hour_to_cyclical, feature_names_out=hour_feature_names)
    return Pipeline([("impute", SimpleImputer(strategy="median")), ("cyclical", encode)])


def _numeric_pipeline(columns: list[str], scaler: str) -> Pipeline:
    """Impute all numeric columns, log-transform the follower count, then scale."""
    followers = Pipeline(
        [
            ("impute", SimpleImputer(strategy="median")),
            ("log", FunctionTransformer(np.log10, feature_names_out="one-to-one")),
        ]
    )
    transformers = [("followers", followers, ["follower_count"])]
    counts = [name for name in columns if name != "follower_count"]
    if counts:
        transformers.append(("counts", SimpleImputer(strategy="median"), counts))
    prepare = ColumnTransformer(transformers, verbose_feature_names_out=False)
    return Pipeline([("prepare", prepare), ("scaler", make_scaler(scaler))])


def _categorical_pipeline() -> Pipeline:
    encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    return Pipeline([("impute", SimpleImputer(strategy="most_frequent")), ("onehot", encoder)])


def build_preprocessor(feature_set: str = "full", scaler: str = "standard") -> ColumnTransformer:
    """Build the unfitted transformer that turns cleaned rows into a numeric matrix.

    Args:
        feature_set: "full" (all seven features) or "base" (the three given ones).
        scaler: "standard" or "minmax", applied to the numeric columns.

    Raises:
        ValueError: if either option is unknown.
    """
    if feature_set not in FEATURE_SETS:
        raise ValueError(
            f"unknown feature_set {feature_set!r}; expected one of {list(FEATURE_SETS)}"
        )
    features = FEATURE_SETS[feature_set]
    numeric = [name for name in features if name in NUMERIC_COLUMNS]
    categorical = [name for name in features if name in ALLOWED_VALUES]
    return ColumnTransformer(
        [
            ("hour", _hour_pipeline(), ["post_hour"]),
            ("numeric", _numeric_pipeline(numeric, scaler), numeric),
            ("categorical", _categorical_pipeline(), categorical),
        ],
        verbose_feature_names_out=False,
    )
