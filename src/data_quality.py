"""Observed video-date cleanup and a conservative collection coverage screen."""

import pandas as pd

from src.target import parse_trending_dates

VIDEO_DATE_KEY = ["video_id", "trending_date"]
MIN_DAILY_COVERAGE_FRACTION = 0.95


def clean_video_dates(
    observations: pd.DataFrame,
) -> tuple[pd.DataFrame, dict[str, int], pd.DataFrame]:
    """Return distinct video dates, removal counts, and conflicting source rows.

    Retain the first source record in each duplicate group. Preserve observations
    from unreliable days so a video's first observed date cannot move forward.
    """
    ids = observations["video_id"].astype("string").str.strip()
    dates = parse_trending_dates(observations["trending_date"])
    valid_ids = ids.str.fullmatch(r"[A-Za-z0-9_-]{11}", na=False)
    valid_keys = valid_ids & dates.notna()
    exact_distinct = observations.loc[valid_keys].drop_duplicates()
    keyed = exact_distinct.assign(
        video_id=ids.loc[exact_distinct.index],
        trending_date=dates.loc[exact_distinct.index],
    )
    conflicts = keyed.loc[keyed.duplicated(VIDEO_DATE_KEY, keep=False)].copy()
    unique = keyed.drop_duplicates(VIDEO_DATE_KEY, keep="first").copy()
    counts = {
        "original_observations": len(observations),
        "original_unique_video_ids": observations["video_id"].nunique(),
        "invalid_id_rows": int((~valid_ids).sum()),
        "invalid_trending_date_rows": int(dates.isna().sum()),
        "invalid_key_rows_removed": int((~valid_keys).sum()),
        "exact_duplicate_rows_removed": int(valid_keys.sum()) - len(exact_distinct),
        "remaining_duplicate_pair_rows_removed": len(keyed) - len(unique),
        "distinct_video_date_rows": len(unique),
    }
    return unique, counts, conflicts


def assess_collection_calendar(calendar: pd.DataFrame) -> pd.DataFrame:
    """Flag absent days and days below 95% of typical distinct-video coverage."""
    review = calendar.copy()
    present = review["row_count"].gt(0)
    if not present.any():
        raise ValueError("The collection calendar has no observed days.")
    typical = review.loc[present, "unique_valid_videos"].median()
    review["missing_collection_date"] = ~present
    review["suspected_partial_date"] = present & review["unique_valid_videos"].lt(
        MIN_DAILY_COVERAGE_FRACTION * typical
    )
    review["reliable_for_primary_labels"] = present & ~review["suspected_partial_date"]
    return review
