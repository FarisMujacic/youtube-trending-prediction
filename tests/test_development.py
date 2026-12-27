"""Portable model, allowlist and cutoff checks without Kaggle data."""

import json

import numpy as np
import pandas as pd
import pytest
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression

from src.config import EXPERIMENT_FEATURES, RANDOM_SEED, TARGET_COLUMN
from src.development import (
    BASELINE, FAMILIES, build_pipeline, check_features, paired_differences, positive_probability,
    validation_scores,
)
from src.freezing import (
    CONFIG_PATH, frozen_pipeline, load_frozen, select_thresholds, threshold_curve, write_json,
)
from src.tuning import REDUNDANT, best_candidates, candidates, compare_candidates, select_features


def reduced():
    return {e: [x for x in names if x not in REDUNDANT] for e, names in EXPERIMENT_FEATURES.items()}


@pytest.mark.parametrize("field", [TARGET_COLUMN, "channel_title", "video_id", "future_likes",
                                   "trending_day_count_7d", "window_end_date"])
def test_pipeline_never_accepts_leakage(field):
    with pytest.raises(ValueError, match="Leakage"):
        build_pipeline("random_forest", ["title_length", field])


def test_require_matched_metadata():
    check_features(reduced())
    for a, b in [
        (["views"], ["views", "likes"]),
        (["title_length"], ["category_id", "likes"]),
        (["title_length"], ["title_length", "likes", "likes"]),
    ]:
        with pytest.raises(ValueError, match="extend"):
            check_features({"A": a, "B": b})


@pytest.mark.parametrize("family,kind,count", [
    ("logistic_regression", LogisticRegression, 10),
    ("random_forest", RandomForestClassifier, 13),
    ("gradient_boosting", GradientBoostingClassifier, 13),
])
def test_candidates_and_estimators_are_reproducible(family, kind, count):
    options = candidates(family)
    assert options == candidates(family)
    assert len(set(json.dumps(p, sort_keys=True) for p in options)) == len(options) == count
    for experiment in ("A", "B"):
        estimator = build_pipeline(family, reduced()[experiment], options[0])[-1]
        assert isinstance(estimator, kind)
        assert estimator.random_state == RANDOM_SEED == 42
        if family == "random_forest":
            assert estimator.n_jobs == 1 and estimator.n_estimators == 300


def test_pipeline_learns_only_training_statistics_and_handles_unknown_category():
    x = pd.DataFrame({"title_length": [1, 3, np.nan, 5], "category_id": [1, 2, 1, 2],
                      "views": [np.nan, 4, 0, 10]})
    pipeline = build_pipeline("logistic_regression", list(x)).fit(x, [0, 1, 0, 1])
    holdout = x.assign(category_id=999, title_length=[np.nan, 0, 1e5, 0])
    assert np.isfinite(positive_probability(pipeline, holdout)).all()
    assert pipeline[0].named_transformers_["numeric"]["imputer"].statistics_[0] == 3
    assert pipeline[0].named_transformers_["log_numeric"]["imputer"].statistics_[0] == 4


def test_probability_uses_class_label():
    class Reversed:
        classes_ = [1, 0]

        def predict_proba(self, x):
            return np.array([[0.7, 0.3]])

    assert positive_probability(Reversed(), [[0]]).item() == 0.7


def test_cutoff_includes_equality_and_breaks_ties():
    y = pd.Series([0, 1])
    for scores, cutoff in [([0.6, 0.61], .61), ([0.2, 0.9], .5), ([.7, .7], .5)]:
        curve = threshold_curve(y, scores)
        assert curve.loc[curve.selected, "threshold"].item() == cutoff
        assert curve.threshold.between(0, 1).all()
    tied = threshold_curve([0, 1, 0, 1], [.39, .40, .59, .60])
    assert tied.loc[tied.selected, "threshold"].item() == .4


@pytest.mark.parametrize("scores", [[0, np.nan], [-.01, 1], [1, 1.01], [np.inf, 1]])
def test_cutoff_rejects_invalid_probabilities(scores):
    with pytest.raises(ValueError, match="probabilities"):
        threshold_curve([0, 1], scores)


def test_selection_stages_reject_test_partition():
    forbidden = pd.DataFrame({"split": ["test"]})
    with pytest.raises(ValueError, match="training"):
        compare_candidates(forbidden, reduced())
    with pytest.raises(ValueError, match="validation"):
        validation_scores(forbidden, forbidden, reduced())
    with pytest.raises(ValueError, match="validation"):
        select_thresholds(forbidden, {}, pd.DataFrame())


def test_search_tie_breaks_by_f1_then_default():
    table = pd.DataFrame({
        "model": ["a", "a", "b", "b"], "candidate": [0, 1, 1, 0],
        "parameters": ["{}"] * 4, "mean_average_precision": [.7] * 4,
        "mean_f1": [.4, .6, .5, .5],
    })
    best, _ = best_candidates(table)
    assert best.candidate.to_dict() == {"a": 1, "b": 0}


@pytest.mark.parametrize("loss,keep_reduced", [(0.001, True), (0.003, False)])
def test_paired_feature_rule_requires_both_experiments(monkeypatch, loss, keep_reduced):
    def scores(train, features, *, defaults_only):
        assert defaults_only
        penalty = loss if features == reduced() else 0
        return pd.DataFrame({"experiment": ["A", "B"], "mean_average_precision": [.7, .8 - penalty]})

    monkeypatch.setattr("src.tuning.compare_candidates", scores)
    features, _ = select_features(pd.DataFrame())
    assert (features == reduced()) == keep_reduced


def test_frozen_round_trip_and_validation_scoring(tmp_path):
    config = load_frozen()
    path = tmp_path / "config.json"
    write_json(path, config)
    assert load_frozen(path) == config
    assert config["features"] == json.loads(CONFIG_PATH.with_name("selected_features.json").read_text())
    x = pd.DataFrame(np.random.default_rng(42).random((20, len(config["features"]["B"]))),
                     columns=config["features"]["B"])
    x[TARGET_COLUMN] = [0, 1, 1, 0, 1] * 4
    for name in config["models"]:
        pipe, columns, threshold = frozen_pipeline(config, name)
        assert 0 <= threshold <= 1
        pipe.fit(x[columns], x[TARGET_COLUMN])
        assert set(pipe.feature_names_in_) == set(columns)
    train, val = x[:15].assign(split="train"), x[15:].assign(split="validation")
    defaults, scores = validation_scores(train, val, config["features"])
    choices, curves, final = select_thresholds(val, scores, defaults)
    assert len(choices) == 6 and curves.selected.sum() == 6
    assert choices.balanced_accuracy.ge(choices.default_balanced_accuracy).all()
    pd.testing.assert_series_equal(final.loc[BASELINE], defaults.loc[BASELINE])
    for label, difference in paired_differences(final).iterrows():
        assert label in FAMILIES.values()
        assert difference.f1 == pytest.approx(final.loc[label + " B", "f1"] - final.loc[label + " A", "f1"])
    config["models"]["Random Forest A"]["threshold"] = 1.1
    write_json(path, config)
    with pytest.raises(ValueError, match="threshold"):
        load_frozen(path)
