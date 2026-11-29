"""Tests for safe first-day feature engineering and allowlists."""

import numpy as np
import pandas as pd
import pytest

from src.config import ENGAGEMENT_FEATURES, METADATA_FEATURES
from src.features import (
    add_engagement_features,
    add_metadata_features,
    get_experiment_features,
    safe_divide,
    validate_feature_allowlist,
)


def test_safe_engagement_ratio_handles_zero_and_missing_denominators() -> None:
    numerator = pd.Series([5, 2, 1, np.nan])
    denominator = pd.Series([10, 0, np.nan, 4])
    result = safe_divide(numerator, denominator)
    assert result.iloc[0] == 0.5
    assert result.iloc[1:].isna().all()


def test_disabled_interactions_are_missing_not_zero() -> None:
    frame = pd.DataFrame(
        {
            "views": [100, 100],
            "likes": [10, 0],
            "dislikes": [2, 0],
            "comment_count": [3, 0],
            "ratings_disabled": [False, True],
            "comments_disabled": [False, True],
        }
    )
    result = add_engagement_features(frame)
    assert result.loc[0, "approval_ratio"] == pytest.approx(10 / 12)
    assert pd.isna(result.loc[1, "like_to_view_ratio"])
    assert pd.isna(result.loc[1, "comment_to_view_ratio"])
    assert pd.isna(result.loc[1, "engagement_rate"])


def test_string_false_disabled_flag_is_not_truthy() -> None:
    frame = pd.DataFrame(
        {
            "views": [100],
            "likes": [10],
            "dislikes": [2],
            "comment_count": [3],
            "ratings_disabled": ["False"],
            "comments_disabled": ["False"],
        }
    )
    result = add_engagement_features(frame)
    assert result.loc[0, "like_to_view_ratio"] == 0.1
    assert result.loc[0, "comment_to_view_ratio"] == 0.03


def test_metadata_features_are_derived_from_first_day_fields() -> None:
    frame = pd.DataFrame(
        {
            "title": ["WOW! Is This Real?"],
            "description": ["Short description"],
            "tags": ["one|two|three"],
            "publish_time": ["2017-10-01T12:00:00Z"],
            "first_trending_date": ["2017-10-02"],
        }
    )
    result = add_metadata_features(frame)
    assert result.loc[0, "title_exclamation_count"] == 1
    assert result.loc[0, "title_question_count"] == 1
    assert result.loc[0, "tag_count"] == 3
    assert result.loc[0, "publication_hour"] == 12
    assert result.loc[0, "publication_lag_days"] == 1
    assert result.loc[0, "hours_to_first_trending"] == 12


def test_same_utc_day_has_zero_calendar_lag_and_missing_description_stays_missing():
    frame = pd.DataFrame({
        "title": ["Example"],
        "description": [None],
        "tags": ["[none]"],
        "publish_time": ["2017-10-01T23:30:00-02:00"],
        "first_trending_date": ["2017-10-02"],
    })
    result = add_metadata_features(frame)
    assert result.loc[0, "publication_lag_days"] == 0
    assert pd.isna(result.loc[0, "description_length"])
    assert "hours_to_first_trending" not in get_experiment_features("A")


def test_invalid_publication_timestamp_preserves_missing_time_features() -> None:
    frame = pd.DataFrame(
        {
            "title": ["Title"],
            "description": ["Description"],
            "tags": ["[none]"],
            "publish_time": ["not-a-timestamp"],
            "first_trending_date": ["2017-10-02"],
        }
    )
    result = add_metadata_features(frame)
    assert pd.isna(result.loc[0, "publication_hour"])
    assert pd.isna(result.loc[0, "publication_weekday"])
    assert pd.isna(result.loc[0, "publication_is_weekend"])


def test_experiment_b_contains_exactly_a_plus_engagement_features() -> None:
    features_a = get_experiment_features("A")
    features_b = get_experiment_features("B")
    assert features_a == METADATA_FEATURES
    assert features_b == features_a + ENGAGEMENT_FEATURES
    assert set(features_a).isdisjoint(ENGAGEMENT_FEATURES)


@pytest.mark.parametrize(
    "column",
    [
        "video_id", "stays_trending_5_of_7", "trending_day_count_7d",
        "window_end_date", "eligible_for_modeling", "views_day_2",
    ],
)
def test_leakage_prone_features_are_rejected(column: str) -> None:
    with pytest.raises(ValueError, match="Leakage-prone"):
        validate_feature_allowlist(["category_id", column])

