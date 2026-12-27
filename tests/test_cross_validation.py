"""Calendar, cohort and positional-index checks for the inner folds."""

from datetime import timedelta

import numpy as np
import pandas as pd
import pytest
from sklearn.model_selection import cross_val_score

from src.config import TARGET_COLUMN
from src.models import make_logistic_regression
from src.splitting import expanding_folds


def training_rows():
    dates = pd.date_range("2020-01-01", periods=50, freq="2D").repeat(2)
    return pd.DataFrame({
        "video_id": [str(i) for i in range(len(dates))],
        "first_trending_date": dates, "split": "train",
        TARGET_COLUMN: [0, 1] * 50, "views": np.arange(100),
    }).sample(frac=1, random_state=42)


def test_expanding_calendar_purge_shared_by_both_experiments():
    frame = training_rows()
    folds, audit = expanding_folds(frame.drop(columns="views"))
    other, _ = expanding_folds(frame)
    previous, validated = set(), set()
    assert len(folds) == 4
    for i, (fit, hold) in enumerate(folds):
        np.testing.assert_equal(fit, other[i][0])
        np.testing.assert_equal(hold, other[i][1])
        assert previous < set(fit)
        assert validated.isdisjoint(hold)
        previous = set(fit)
        validated.update(hold)
        a, b = frame.iloc[fit], frame.iloc[hold]
        assert set(a.video_id).isdisjoint(b.video_id)
        assert a.first_trending_date.max() + timedelta(days=6) < b.first_trending_date.min()
        assert set(a.first_trending_date).isdisjoint(b.first_trending_date)
        for block in (a, b):
            assert block.first_trending_date.value_counts().eq(2).all()
            assert set(block[TARGET_COLUMN]) == {0, 1}
        row = audit.iloc[i]
        assert row.purged_videos == 6  # three dates, two videos each
        assert len(fit) + len(hold) + row.future_videos + row.purged_videos == len(frame)
    scores = cross_val_score(make_logistic_regression(), frame[["views"]], frame[TARGET_COLUMN],
                             cv=folds, error_score="raise")
    assert np.isfinite(scores).all()


@pytest.mark.parametrize("invalid", ["purged", "validation", "test", None])
def test_nontraining_rows_rejected(invalid):
    frame = training_rows()
    frame.loc[0, "split"] = invalid
    with pytest.raises(ValueError, match="training"):
        expanding_folds(frame)


def test_rejects_invalid_calendar_ids_and_class_coverage():
    frame = training_rows()
    with pytest.raises(ValueError, match="at least 6"):
        expanding_folds(frame, purge_days=5)
    with pytest.raises(ValueError, match="video ID"):
        expanding_folds(frame.assign(video_id="same"))
    with pytest.raises(ValueError, match="dates"):
        expanding_folds(frame.assign(first_trending_date=pd.NaT))
    with pytest.raises(ValueError, match="both classes"):
        expanding_folds(frame.assign(**{TARGET_COLUMN: 1}))
