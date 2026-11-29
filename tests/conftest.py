"""Shared fixtures: small, deterministic datasets."""

import matplotlib
import pandas as pd
import pytest

from engagement.config import SEED
from engagement.data import generate_dataset

SMALL_N = 400

matplotlib.use("Agg")


@pytest.fixture(scope="session")
def clean_df() -> pd.DataFrame:
    """A small dataset without injected noise. Do not mutate."""
    return generate_dataset(SMALL_N, SEED, inject_noise=False)


@pytest.fixture(scope="session")
def dirty_df() -> pd.DataFrame:
    """A small dataset with injected noise. Do not mutate."""
    return generate_dataset(SMALL_N, SEED)
