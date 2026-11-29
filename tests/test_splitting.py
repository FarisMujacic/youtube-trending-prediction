"""Tests for chronological, video-disjoint, purged partitions."""

from datetime import timedelta

import pandas as pd
import pytest

from src.splitting import (
    assert_valid_splits, load_development_partition, make_chronological_split_labels,
)


def _frame() -> pd.DataFrame:
    dates = pd.date_range("2017-01-01", periods=120, freq="D")
    return pd.DataFrame(
        {
            "video_id": [f"video-{index:03d}" for index in range(len(dates))],
            "first_trending_date": dates,
        }
    )


def test_split_assignments_have_no_overlapping_video_ids() -> None:
    frame = _frame()
    labels = make_chronological_split_labels(frame)
    split_ids = {
        name: set(frame.loc[labels.eq(name), "video_id"])
        for name in ("train", "validation", "test")
    }
    assert split_ids["train"].isdisjoint(split_ids["validation"])
    assert split_ids["train"].isdisjoint(split_ids["test"])
    assert split_ids["validation"].isdisjoint(split_ids["test"])
    assert_valid_splits(frame, labels)


def test_same_first_observed_date_stays_in_one_partition() -> None:
    frame = _frame()
    duplicate = frame.iloc[[30]].assign(video_id="another-video")
    frame = pd.concat([frame, duplicate], ignore_index=True)
    labels = make_chronological_split_labels(frame)
    by_date = pd.DataFrame({"date": frame["first_trending_date"], "split": labels})
    assert by_date.groupby("date")["split"].nunique().max() == 1


def test_target_windows_do_not_overlap_later_partitions() -> None:
    frame = _frame()
    labels = make_chronological_split_labels(frame, purge_days=6)
    assert_valid_splits(frame, labels, purge_days=6)
    train_max = frame.loc[labels.eq("train"), "first_trending_date"].max()
    validation_min = frame.loc[labels.eq("validation"), "first_trending_date"].min()
    validation_max = frame.loc[labels.eq("validation"), "first_trending_date"].max()
    test_min = frame.loc[labels.eq("test"), "first_trending_date"].min()
    assert train_max + timedelta(days=6) < validation_min
    assert validation_max + timedelta(days=6) < test_min


def test_split_validation_rejects_reused_video_id() -> None:
    frame = _frame()
    labels = make_chronological_split_labels(frame)
    validation_index = labels[labels.eq("validation")].index[0]
    frame.loc[validation_index, "video_id"] = frame.loc[
        labels[labels.eq("train")].index[0], "video_id"
    ]
    with pytest.raises(AssertionError, match="overlap"):
        assert_valid_splits(frame, labels)


def test_split_builder_rejects_gap_shorter_than_target_window() -> None:
    with pytest.raises(ValueError, match="at least 6"):
        make_chronological_split_labels(_frame(), purge_days=5)


def test_split_validation_rejects_unassigned_and_empty_partitions() -> None:
    frame = _frame()
    labels = make_chronological_split_labels(frame)
    with pytest.raises(AssertionError, match="aligned"):
        assert_valid_splits(frame, labels.iloc[:-1])
    with pytest.raises(AssertionError, match="nonempty"):
        assert_valid_splits(frame, labels.mask(labels.eq("test"), "purged"))


def test_split_validation_rejects_a_target_window_crossing_the_boundary() -> None:
    frame = _frame()
    labels = make_chronological_split_labels(frame)
    last_train = labels[labels.eq("train")].index[-1]
    labels.loc[last_train + 1] = "validation"
    with pytest.raises(AssertionError, match="target window overlaps"):
        assert_valid_splits(frame, labels)


def test_video_count_cutoffs_keep_uneven_date_cohorts_together() -> None:
    frame = _frame()
    extras = frame.iloc[:40].assign(video_id=lambda x: "extra-" + x["video_id"])
    frame = pd.concat([frame, extras], ignore_index=True)
    original = make_chronological_split_labels(frame)
    balanced = make_chronological_split_labels(frame, balance_by="videos")
    desired = len(frame) * 0.6
    assert abs(balanced.eq("train").sum() - desired) < abs(original.eq("train").sum() - desired)
    assert_valid_splits(frame, balanced)


def test_development_loader_skips_test_csv_records_with_multiline_fields(tmp_path) -> None:
    frame = _frame().iloc[:4].assign(title=["x\ny", "validation", "z\nw", "train"])
    path = tmp_path / "first_day.csv"
    frame.to_csv(path, index=False)
    definition = frame.assign(split=["test", "validation", "purged", "train"])
    result = load_development_partition(path, definition, "train")
    assert result["title"].tolist() == ["train"]
    with pytest.raises(ValueError, match="only train and validation"):
        load_development_partition(path, definition, "test")

