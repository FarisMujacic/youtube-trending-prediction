"""Synthetic tests for the exact seven-calendar-day target definition."""

import pandas as pd

from src.config import TARGET_COLUMN
from src.target import build_video_targets, select_first_day_records


def _calendar(*, missing: str | None = None) -> pd.DatetimeIndex:
    dates = pd.date_range("2017-10-01", "2017-10-20", freq="D")
    return dates if missing is None else dates[dates != pd.Timestamp(missing)]


def _observations(video_id: str, dates: list[str]) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "video_id": [video_id] * len(dates),
            "trending_date": pd.to_datetime(dates).strftime("%y.%d.%m"),
        }
    )


def _target_for(observations: pd.DataFrame, calendar=None) -> pd.Series:
    targets = build_video_targets(
        observations,
        collection_dates=_calendar() if calendar is None else calendar,
    )
    return targets.iloc[0]


def test_exactly_five_appearances_within_seven_days_is_positive() -> None:
    row = _target_for(
        _observations("video-a", ["2017-10-02", "2017-10-03", "2017-10-04", "2017-10-05", "2017-10-06"])
    )
    assert row["trending_day_count_7d"] == 5
    assert row[TARGET_COLUMN] == 1


def test_fewer_than_five_appearances_is_negative() -> None:
    row = _target_for(
        _observations("video-a", ["2017-10-02", "2017-10-03", "2017-10-05", "2017-10-08"])
    )
    assert row["trending_day_count_7d"] == 4
    assert row[TARGET_COLUMN] == 0


def test_non_consecutive_appearances_count() -> None:
    row = _target_for(
        _observations("video-a", ["2017-10-02", "2017-10-04", "2017-10-05", "2017-10-07", "2017-10-08"])
    )
    assert row["trending_day_count_7d"] == 5
    assert row[TARGET_COLUMN] == 1


def test_duplicate_observations_on_same_date_count_once() -> None:
    row = _target_for(
        _observations("video-a", ["2017-10-02", "2017-10-03", "2017-10-03", "2017-10-04", "2017-10-05"])
    )
    assert row["trending_day_count_7d"] == 4
    assert row[TARGET_COLUMN] == 0


def test_appearances_outside_window_are_ignored() -> None:
    row = _target_for(
        _observations("video-a", ["2017-10-02", "2017-10-03", "2017-10-04", "2017-10-10", "2017-10-11"])
    )
    assert row["trending_day_count_7d"] == 3
    assert row[TARGET_COLUMN] == 0


def test_incomplete_right_window_has_no_target() -> None:
    observations = _observations("video-a", ["2017-10-18", "2017-10-19", "2017-10-20"])
    row = _target_for(observations)
    assert not row["complete_collection_window"]
    assert pd.isna(row[TARGET_COLUMN])


def test_missing_collection_date_has_no_target() -> None:
    observations = _observations("video-a", ["2017-10-02", "2017-10-03", "2017-10-05"])
    row = _target_for(observations, calendar=_calendar(missing="2017-10-04"))
    assert not row["complete_collection_window"]
    assert pd.isna(row[TARGET_COLUMN])


def test_first_collection_day_is_flagged_as_left_censored() -> None:
    observations = _observations("video-a", ["2017-10-01", "2017-10-02", "2017-10-03"])
    row = _target_for(observations)
    assert row["possibly_left_censored"]
    assert not row["eligible_for_modeling"]
    assert pd.isna(row[TARGET_COLUMN])


def test_modeling_table_contains_one_row_per_video() -> None:
    observations = pd.concat(
        [
            _observations(" video-a ", ["2017-10-02", "2017-10-03", "2017-10-04", "2017-10-05", "2017-10-06"]),
            _observations("video-b", ["2017-10-03", "2017-10-05"]),
        ],
        ignore_index=True,
    )
    observations["title"] = [f"row-{index}" for index in observations.index]
    targets = build_video_targets(observations, collection_dates=_calendar())
    modeling = select_first_day_records(observations, targets)
    assert modeling["video_id"].is_unique
    assert set(modeling["video_id"]) == {"video-a", "video-b"}
    assert modeling.set_index("video_id")["title"].to_dict() == {
        "video-a": "row-0",
        "video-b": "row-5",
    }


def test_unreliable_first_day_is_kept_as_window_start() -> None:
    observations = _observations("video-a", ["2017-10-02", "2017-10-03", "2017-10-04"])
    row = _target_for(observations, calendar=_calendar(missing="2017-10-02"))
    assert row["first_trending_date"] == pd.Timestamp("2017-10-02")
    assert not row["eligible_for_modeling"]
    assert pd.isna(row[TARGET_COLUMN])


def test_removing_unreliable_date_does_not_move_left_censoring_flag() -> None:
    observations = pd.concat(
        [
            _observations("video-a", ["2017-10-01"]),
            _observations("video-b", ["2017-10-02"]),
        ],
        ignore_index=True,
    )
    targets = build_video_targets(
        observations, collection_dates=_calendar(missing="2017-10-01")
    ).set_index("video_id")
    assert targets.loc["video-a", "possibly_left_censored"]
    assert not targets.loc["video-b", "possibly_left_censored"]
    assert targets.loc["video-b", TARGET_COLUMN] == 0

