"""Tests for the package metadata."""

from importlib.metadata import version

import engagement


def test_version_matches_package_metadata():
    assert engagement.__version__ == version("engagement")
