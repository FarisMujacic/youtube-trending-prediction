"""Construction of the seven-calendar-day video-level target."""

from __future__ import annotations

from collections.abc import Iterable
from datetime import timedelta

import pandas as pd

from src.config import (
    POSITIVE_TARGET_MIN_DAYS,
    PREDICTION_WINDOW_DAYS,
    TARGET_COLUMN,
)


def parse_trending_dates(values: pd.Series) -> pd.Series:
    """Parse Kaggle's two-digit-year/day/month values (``yy.dd.mm``)."""
    if pd.api.types.is_datetime64_any_dtype(values):
        return pd.to_datetime(values, errors="coerce").dt.normalize()
    return pd.to_datetime(values, format="%y.%d.%m", errors="coerce").dt.normalize()


def _normalize_video_ids(values: pd.Series) -> pd.Series:
    ids = values.astype("string").str.strip()
    return ids.mask(ids.eq(""))


def build_video_targets(
    observations: pd.DataFrame,
    collection_dates: Iterable[object] | None = None,
    *,
    video_id_column: str = "video_id",
    trending_date_column: str = "trending_date",
) -> pd.DataFrame:
    """Create one target row per video without treating missing days as absence.

    Pass the audited reliable collection dates as dates or ISO date strings.
    If omitted, the provisional calendar uses all parsed dates in the input.
    Keep observations from unreliable dates in the input so the first observed
    date stays fixed. A target requires seven reliable collection dates and a
    first appearance after the collection start. Duplicate video-date rows count once.

    The returned audit columns retain coverage and censoring information. Rows
    without reliable windows have a missing nullable-integer target.
    """
    required = {video_id_column, trending_date_column}
    missing = sorted(required - set(observations.columns))
    if missing:
        raise ValueError(f"Missing target-construction columns: {missing}")

    daily = observations[[video_id_column, trending_date_column]].copy()
    daily[trending_date_column] = parse_trending_dates(daily[trending_date_column])
    observed_dates = pd.DatetimeIndex(daily[trending_date_column].dropna().unique())
    daily[video_id_column] = _normalize_video_ids(daily[video_id_column])
    daily = daily.dropna(subset=[video_id_column, trending_date_column])
    daily = daily.drop_duplicates([video_id_column, trending_date_column])
    daily = daily.sort_values([video_id_column, trending_date_column])
    if daily.empty:
        raise ValueError("No valid video-date observations remain after basic validation.")

    if collection_dates is None:
        reliable_dates = observed_dates
    else:
        reliable_dates = pd.DatetimeIndex(
            pd.to_datetime(list(collection_dates), errors="coerce")
        ).dropna()
    reliable_dates = reliable_dates.normalize()
    if reliable_dates.empty:
        raise ValueError("The collection calendar contains no valid dates.")

    collection_date_set = set(reliable_dates)
    collection_start = min(observed_dates.min(), reliable_dates.min())
    records: list[dict[str, object]] = []

    for video_id, group in daily.groupby(video_id_column, sort=False):
        first_date = group[trending_date_column].min()
        window_end = first_date + timedelta(days=PREDICTION_WINDOW_DAYS - 1)
        required_dates = pd.date_range(first_date, window_end, freq="D")
        complete_window = all(date in collection_date_set for date in required_dates)
        possibly_left_censored = first_date == collection_start
        count = int(
            group[trending_date_column].between(first_date, window_end).sum()
        )
        eligible = bool(complete_window and not possibly_left_censored)
        target = int(count >= POSITIVE_TARGET_MIN_DAYS) if eligible else pd.NA
        records.append(
            {
                video_id_column: video_id,
                "first_trending_date": first_date,
                "window_end_date": window_end,
                "trending_day_count_7d": count,
                "complete_collection_window": bool(complete_window),
                "possibly_left_censored": bool(possibly_left_censored),
                "eligible_for_modeling": eligible,
                TARGET_COLUMN: target,
            }
        )

    result = pd.DataFrame.from_records(records)
    result[TARGET_COLUMN] = result[TARGET_COLUMN].astype("Int64")
    return result.sort_values(["first_trending_date", video_id_column]).reset_index(
        drop=True
    )


def select_first_day_records(
    observations: pd.DataFrame,
    targets: pd.DataFrame,
    *,
    video_id_column: str = "video_id",
    trending_date_column: str = "trending_date",
) -> pd.DataFrame:
    """Return one eligible first-day feature row per video, joined to its target.

    Duplicate video-date rows are resolved deterministically by original row order.
    A richer policy must be decided and documented after raw-data inspection.
    """
    daily = observations.copy()
    daily[trending_date_column] = parse_trending_dates(daily[trending_date_column])
    daily[video_id_column] = _normalize_video_ids(daily[video_id_column])
    daily = daily.dropna(subset=[video_id_column, trending_date_column])
    daily = daily.drop_duplicates([video_id_column, trending_date_column], keep="first")
    eligible_targets = targets.loc[
        targets["eligible_for_modeling"],
        [
            video_id_column,
            "first_trending_date",
            "window_end_date",
            "trending_day_count_7d",
            TARGET_COLUMN,
        ],
    ]
    result = daily.merge(
        eligible_targets,
        left_on=[video_id_column, trending_date_column],
        right_on=[video_id_column, "first_trending_date"],
        how="inner",
        validate="one_to_one",
    )
    if len(result) != len(eligible_targets) or not result[video_id_column].is_unique:
        raise AssertionError("Every eligible video must have exactly one first-day row.")
    return result

