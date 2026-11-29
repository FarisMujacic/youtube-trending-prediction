"""First-observed-day feature engineering with explicit leakage controls."""

from __future__ import annotations

from collections.abc import Iterable

import numpy as np
import pandas as pd

from src.config import EXPERIMENT_FEATURES


def safe_divide(numerator: pd.Series, denominator: pd.Series) -> pd.Series:
    """Divide series and return NaN for zero, missing, or invalid denominators."""
    numerator_numeric = pd.to_numeric(numerator, errors="coerce")
    denominator_numeric = pd.to_numeric(denominator, errors="coerce")
    valid = denominator_numeric.notna() & denominator_numeric.ne(0)
    result = pd.Series(np.nan, index=numerator.index, dtype="float64")
    result.loc[valid] = numerator_numeric.loc[valid] / denominator_numeric.loc[valid]
    return result.replace([np.inf, -np.inf], np.nan)


def _uppercase_ratio(value: object) -> float:
    text = "" if pd.isna(value) else str(value)
    letters = [character for character in text if character.isalpha()]
    if not letters:
        return 0.0
    return sum(character.isupper() for character in letters) / len(letters)


def _tag_count(value: object) -> int:
    if pd.isna(value):
        return 0
    text = str(value).strip()
    if not text or text.lower() == "[none]":
        return 0
    return sum(bool(tag.strip()) for tag in text.split("|"))


def _coerce_boolean_flag(values: pd.Series) -> pd.Series:
    """Parse common source boolean representations into nullable booleans."""
    normalized = values.astype("string").str.strip().str.lower()
    return normalized.map(
        {
            "true": True,
            "false": False,
            "1": True,
            "0": False,
            "yes": True,
            "no": False,
        }
    ).astype("boolean")


def add_metadata_features(frame: pd.DataFrame) -> pd.DataFrame:
    """Add candidate metadata features using only the first-observed-day row.

    The caller must first reduce the daily table to one first-day row per video.
    Required time columns are parsed defensively; invalid values become NaN/NaT.
    """
    required = {"title", "description", "tags", "publish_time", "first_trending_date"}
    missing = sorted(required - set(frame.columns))
    if missing:
        raise ValueError(f"Missing columns for metadata feature engineering: {missing}")

    result = frame.copy()
    title = result["title"].fillna("").astype(str)
    description = result["description"].astype("string")
    published = pd.to_datetime(result["publish_time"], errors="coerce", utc=True)
    first_trending = pd.to_datetime(
        result["first_trending_date"], errors="coerce", utc=True
    )

    result["title_length"] = title.str.len()
    result["title_word_count"] = title.str.findall(r"\b\w+\b").str.len()
    result["title_uppercase_ratio"] = result["title"].map(_uppercase_ratio)
    result["title_exclamation_count"] = title.str.count("!")
    result["title_question_count"] = title.str.count(r"\?")
    result["description_length"] = description.str.len()
    result["tag_count"] = result["tags"].map(_tag_count)
    publication_weekday = published.dt.day_of_week.astype("Int64")
    publication_is_weekend = publication_weekday.ge(5).astype("Int64")
    publication_is_weekend = publication_is_weekend.mask(
        publication_weekday.isna(), pd.NA
    )
    result["publication_hour"] = published.dt.hour.astype("Int64")
    result["publication_weekday"] = publication_weekday
    result["publication_is_weekend"] = publication_is_weekend
    lag_days = (first_trending.dt.normalize() - published.dt.normalize()).dt.days
    result["publication_lag_days"] = lag_days.where(lag_days.ge(0))
    # Preserve the midnight-based diagnostic for existing callers.
    result["hours_to_first_trending"] = (
        first_trending - published
    ).dt.total_seconds() / 3600
    return result


def add_engagement_features(frame: pd.DataFrame) -> pd.DataFrame:
    """Add first-day engagement ratios while preserving unavailable measurements.

    Counts affected by disabled ratings/comments become missing rather than genuine
    zeros. Disabled-state indicators remain available to distinguish these values.
    """
    required = {
        "views",
        "likes",
        "dislikes",
        "comment_count",
        "ratings_disabled",
        "comments_disabled",
    }
    missing = sorted(required - set(frame.columns))
    if missing:
        raise ValueError(f"Missing columns for engagement feature engineering: {missing}")

    result = frame.copy()
    for column in ("views", "likes", "dislikes", "comment_count"):
        counts = pd.to_numeric(result[column], errors="coerce")
        result[column] = counts.where(counts.ge(0) & np.isfinite(counts))

    result["ratings_disabled"] = _coerce_boolean_flag(result["ratings_disabled"])
    result["comments_disabled"] = _coerce_boolean_flag(result["comments_disabled"])
    ratings_disabled = result["ratings_disabled"].fillna(False)
    comments_disabled = result["comments_disabled"].fillna(False)
    result.loc[ratings_disabled, ["likes", "dislikes"]] = np.nan
    result.loc[comments_disabled, "comment_count"] = np.nan

    result["like_to_view_ratio"] = safe_divide(result["likes"], result["views"])
    result["dislike_to_view_ratio"] = safe_divide(result["dislikes"], result["views"])
    result["comment_to_view_ratio"] = safe_divide(
        result["comment_count"], result["views"]
    )
    result["engagement_rate"] = safe_divide(
        result[["likes", "dislikes", "comment_count"]].sum(
            axis=1, min_count=3
        ),
        result["views"],
    )
    result["approval_ratio"] = safe_divide(
        result["likes"], result["likes"] + result["dislikes"]
    )
    return result


def validate_feature_allowlist(features: Iterable[str]) -> tuple[str, ...]:
    """Accept only configured first-day candidates."""
    selected = tuple(features)
    prohibited = sorted(set(selected) - set(EXPERIMENT_FEATURES["B"]))
    if prohibited:
        raise ValueError(f"Leakage-prone or unlisted features are not allowed: {prohibited}")
    return selected


def get_experiment_features(experiment: str) -> tuple[str, ...]:
    """Return the centralized allowlist for Experiment A or B."""
    key = experiment.upper()
    if key not in EXPERIMENT_FEATURES:
        raise ValueError("Experiment must be 'A' or 'B'.")
    return validate_feature_allowlist(EXPERIMENT_FEATURES[key])

