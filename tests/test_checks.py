"""Tests for the sanity checks of a finished run."""

import json
from dataclasses import replace

import pandas as pd
import pytest

from engagement.checks import CheckContext, SanityCheckError, run_sanity_checks
from engagement.cleaning import clean_dataset
from engagement.config import RESULT_KEYS, SEED
from engagement.data import generate_dataset
from engagement.features import split_data
from engagement.models import get_model_configs, tune_models


@pytest.fixture(scope="module")
def context(tmp_path_factory):
    clean, _ = clean_dataset(generate_dataset(400, SEED))
    x_train, x_test, y_train, y_test = split_data(clean)
    configs = get_model_configs(fast=True)
    tuned = tune_models(x_train, y_train, {"Dummy": configs["Dummy"]}, n_jobs=1)
    path = tmp_path_factory.mktemp("checks") / "results.json"
    path.write_text(json.dumps(dict.fromkeys(RESULT_KEYS, {})), encoding="utf-8")
    return CheckContext(
        clean=clean,
        x_train=x_train,
        x_test=x_test,
        y_train=y_train,
        y_test=y_test,
        best_pipeline=tuned["Dummy"].estimator,
        best_model="SVM",
        metrics={"Dummy": {"f1_macro": 0.19}, "SVM": {"f1_macro": 0.80}},
        rejected_inputs=[{"case": "a", "rejected": True}],
        results_path=path,
    )


def test_a_sound_run_passes_every_check(context):
    lines = run_sanity_checks(context)
    assert len(lines) == 10
    assert all(line.startswith("PASS: ") for line in lines)


def _leak(c):
    return replace(c, x_train=c.x_train.assign(likes=1))


def _duplicate(c):
    return replace(c, clean=pd.concat([c.clean, c.clean.head(1)]))


def _unlabeled(c):
    return replace(c, y_test=c.y_test.mask(c.y_test.index == c.y_test.index[0]))


def _overlap(c):
    return replace(c, x_test=pd.concat([c.x_test, c.x_train.head(1)]))


def _unstratified(c):
    return replace(c, y_test=pd.Series("Low", index=c.y_test.index))


def _missing_feature(c):
    class Narrow:
        def get_feature_names_out(self):
            return ["only"]

    class Model:
        named_steps = {"preprocess": Narrow()}

    return replace(c, best_pipeline=Model())


def _weak_model(c):
    return replace(c, metrics={**c.metrics, "KNN": {"f1_macro": 0.10}})


def _out_of_range(c):
    return replace(c, metrics={**c.metrics, "SVM": {"f1_macro": 0.99}})


def _accepted_input(c):
    return replace(c, rejected_inputs=[{"case": "bad", "rejected": False}])


def _unreadable(c):
    return replace(c, results_path=c.results_path.with_name("absent.json"))


@pytest.mark.parametrize(
    ("break_it", "message"),
    [
        (_leak, "leakage"),
        (_duplicate, "duplicate"),
        (_unlabeled, "label"),
        (_overlap, "disjoint"),
        (_unstratified, "stratified"),
        (_missing_feature, "22"),
        (_weak_model, "baseline"),
        (_out_of_range, "range"),
        (_accepted_input, "invalid"),
        (_unreadable, "results"),
    ],
)
def test_each_broken_property_fails_its_check(context, break_it, message):
    with pytest.raises(SanityCheckError, match=message):
        run_sanity_checks(break_it(context))


def test_results_without_all_sections_fail(context, tmp_path):
    path = tmp_path / "partial.json"
    path.write_text("{}", encoding="utf-8")
    with pytest.raises(SanityCheckError, match="results"):
        run_sanity_checks(replace(context, results_path=path))
