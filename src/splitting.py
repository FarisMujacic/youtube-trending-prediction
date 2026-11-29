"""Chronological partitioning with target-window purging."""

from __future__ import annotations

from datetime import timedelta
from pathlib import Path

import pandas as pd

from src.config import TEMPORAL_PURGE_DAYS


def _validate_purge_days(purge_days: int) -> None:
    if purge_days < TEMPORAL_PURGE_DAYS:
        raise ValueError(f"purge_days must be at least {TEMPORAL_PURGE_DAYS}.")


def make_chronological_split_labels(
    frame: pd.DataFrame,
    *,
    date_column: str = "first_trending_date",
    train_fraction: float = 0.60,
    validation_fraction: float = 0.20,
    purge_days: int = TEMPORAL_PURGE_DAYS,
    balance_by: str = "dates",
) -> pd.Series:
    """Assign train/validation/test labels by whole dates with purge gaps.

    Choose approximate boundaries by distinct dates or by cumulative video counts
    (the nearest whole-date cutoffs). Label the next purge_days calendar dates
    after each boundary as purged.
    """
    if not (0 < train_fraction < 1 and 0 < validation_fraction < 1):
        raise ValueError("Split fractions must be between zero and one.")
    if train_fraction + validation_fraction >= 1:
        raise ValueError("Train and validation fractions must leave room for test data.")
    _validate_purge_days(purge_days)

    dates = pd.to_datetime(frame[date_column], errors="coerce").dt.normalize()
    if dates.isna().any():
        raise ValueError(f"{date_column} contains missing or invalid values.")
    unique_dates = pd.DatetimeIndex(dates.unique()).sort_values()
    if len(unique_dates) < 3:
        raise ValueError("At least three distinct first-observed dates are required.")

    if balance_by == "videos":
        cumulative = dates.value_counts().reindex(unique_dates).cumsum()
        train_cutoff = cumulative.iloc[:-2].sub(len(dates) * train_fraction).abs().idxmin()
        validation_candidates = cumulative.iloc[:-1].loc[lambda c: c.index > train_cutoff]
        validation_cutoff = validation_candidates.sub(
            len(dates) * (train_fraction + validation_fraction)
        ).abs().idxmin()
    elif balance_by == "dates":
        train_index = max(
            0, min(len(unique_dates) - 3, int(len(unique_dates) * train_fraction) - 1)
        )
        validation_index = max(
            train_index + 1,
            min(
                len(unique_dates) - 2,
                int(len(unique_dates) * (train_fraction + validation_fraction)) - 1,
            ),
        )
        train_cutoff = unique_dates[train_index]
        validation_cutoff = unique_dates[validation_index]
    else:
        raise ValueError("balance_by must be 'dates' or 'videos'.")
    validation_start = train_cutoff + timedelta(days=purge_days + 1)
    test_start = validation_cutoff + timedelta(days=purge_days + 1)

    labels = pd.Series("purged", index=frame.index, dtype="string", name="split")
    labels.loc[dates.le(train_cutoff)] = "train"
    labels.loc[dates.ge(validation_start) & dates.le(validation_cutoff)] = "validation"
    labels.loc[dates.ge(test_start)] = "test"

    required = {"train", "validation", "test"}
    missing_splits = required - set(labels)
    if missing_splits:
        raise ValueError(
            "Date range is too short for the requested fractions and purge gaps; "
            f"empty partitions: {sorted(missing_splits)}."
        )
    return labels


def assert_valid_splits(
    frame: pd.DataFrame,
    labels: pd.Series,
    *,
    video_id_column: str = "video_id",
    date_column: str = "first_trending_date",
    purge_days: int = TEMPORAL_PURGE_DAYS,
) -> None:
    """Assert video disjointness and safe target-window boundaries."""
    _validate_purge_days(purge_days)
    names = ("train", "validation", "test")
    if not labels.index.equals(frame.index) or not labels.isin((*names, "purged")).all():
        raise AssertionError("Every row must have an aligned, valid split label.")
    dates = pd.to_datetime(frame[date_column], errors="coerce").dt.normalize()
    if dates.isna().any():
        raise AssertionError("Every split row must have a valid first-observed date.")
    if labels.groupby(dates).nunique().gt(1).any():
        raise AssertionError("All videos from the same date must share a split label.")
    ids = frame[video_id_column]
    if ids.isna().any() or not ids.is_unique:
        raise AssertionError("Video IDs cannot overlap or be missing in the split definition.")
    aligned = frame.assign(_split=labels, _date=dates)
    partitions = {
        name: aligned.loc[aligned["_split"].eq(name)]
        for name in names
    }
    if any(partition.empty for partition in partitions.values()):
        raise AssertionError("Train, validation, and test must all be nonempty.")
    for earlier, later in (("train", "validation"), ("validation", "test")):
        earlier_max = partitions[earlier]["_date"].max()
        later_min = partitions[later]["_date"].min()
        if earlier_max + timedelta(days=purge_days) >= later_min:
            raise AssertionError(
                f"The {earlier} target window overlaps the {later} partition."
            )


def save_split_definition(
    frame: pd.DataFrame,
    labels: pd.Series,
    path: Path,
    *,
    video_id_column: str = "video_id",
    date_column: str = "first_trending_date",
) -> None:
    """Persist the reproducible video/date/split assignment as CSV."""
    path.parent.mkdir(parents=True, exist_ok=True)
    definition = frame[[video_id_column, date_column]].copy()
    definition["split"] = labels
    definition.to_csv(path, index=False)


def load_development_partition(
    path: Path, definition: pd.DataFrame, partition: str
) -> pd.DataFrame:
    """Read only the requested train or validation records from the modeling CSV."""
    if partition not in ("train", "validation"):
        raise ValueError("This loader allows only train and validation.")

    keys = ["video_id", "first_trending_date"]
    read_options = {"dtype": {"video_id": "string"}, "parse_dates": ["first_trending_date"]}
    metadata = pd.read_csv(path, usecols=keys, **read_options)
    expected = definition.loc[definition["split"].eq(partition), keys].sort_values("video_id")
    include = metadata["video_id"].isin(expected["video_id"])
    selected = metadata.loc[include, keys].sort_values("video_id")
    pd.testing.assert_frame_equal(
        selected.reset_index(drop=True), expected.reset_index(drop=True), check_dtype=False
    )

    # The C parser counts CSV records, including quoted fields with embedded newlines.
    skip = (metadata.index[~include] + 1).tolist()
    rows = pd.read_csv(path, skiprows=skip, engine="c", **read_options)
    pd.testing.assert_frame_equal(
        rows[keys].reset_index(drop=True), metadata.loc[include, keys].reset_index(drop=True)
    )
    return rows

