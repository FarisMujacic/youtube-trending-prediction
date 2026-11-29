"""Regression cases informed by the US coverage and conflict audit."""

import pandas as pd

from src.config import TARGET_COLUMN
from src.data_quality import assess_collection_calendar, clean_video_dates
from src.target import build_video_targets


def test_distinct_coverage_flags_duplicates_that_disguise_a_short_day():
    calendar = pd.DataFrame(
        {
            "row_count": [200, 196, 199, 0, 200, 190, 200, 200, 200],
            "unique_valid_videos": [200, 196, 149, 0, 200, 190, 200, 200, 200],
        }
    )
    audit = assess_collection_calendar(calendar)

    assert audit.index[audit["suspected_partial_date"]].tolist() == [2]
    assert audit.index[audit["missing_collection_date"]].tolist() == [3]
    assert audit.index[~audit["reliable_for_primary_labels"]].tolist() == [2, 3]


def test_conflicting_first_day_is_preserved_even_if_the_date_is_unreliable():
    observations = pd.DataFrame(
        {
            "video_id": ["AAAAAAAAAAA"] * 4 + ["invalid"],
            "trending_date": ["18.02.05", "18.02.05", "18.02.05", "18.03.05", "18.03.05"],
            "likes": [10, 10, 12, 15, 5],
        }
    )
    clean, counts, conflicts = clean_video_dates(observations)
    reliable_dates = pd.date_range("2018-05-01", "2018-05-12").difference(
        [pd.Timestamp("2018-05-02")]
    )
    target = build_video_targets(clean, reliable_dates).iloc[0]

    assert counts["invalid_key_rows_removed"] == 1
    assert counts["exact_duplicate_rows_removed"] == 1
    assert counts["remaining_duplicate_pair_rows_removed"] == 1
    assert conflicts["likes"].tolist() == [10, 12]
    assert clean["likes"].tolist() == [10, 15]
    assert target["first_trending_date"] == pd.Timestamp("2018-05-02")
    assert pd.isna(target[TARGET_COLUMN])
