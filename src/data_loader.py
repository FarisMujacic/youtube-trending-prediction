"""Dataset loading and schema validation utilities."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from src.config import ORIGINAL_COLUMNS, US_CATEGORIES_PATH, US_VIDEOS_PATH


def verify_required_files(
    videos_path: Path = US_VIDEOS_PATH,
    categories_path: Path = US_CATEGORIES_PATH,
) -> None:
    """Raise a clear error when either required Kaggle file is absent."""
    missing = [path for path in (videos_path, categories_path) if not path.is_file()]
    if missing:
        formatted = "\n".join(f"- {path}" for path in missing)
        raise FileNotFoundError(
            "Required raw data files were not found:\n"
            f"{formatted}\nSee data/README.md for download and placement instructions."
        )


def validate_original_schema(frame: pd.DataFrame) -> None:
    """Check that the known 16-column US schema is present without requiring order."""
    expected = set(ORIGINAL_COLUMNS)
    actual = set(frame.columns)
    missing = sorted(expected - actual)
    unexpected = sorted(actual - expected)
    if missing or unexpected:
        raise ValueError(
            "Unexpected USvideos.csv schema. "
            f"Missing columns: {missing or 'none'}; "
            f"unexpected columns: {unexpected or 'none'}."
        )


def load_us_videos(path: Path = US_VIDEOS_PATH) -> pd.DataFrame:
    """Load the raw US observation table and validate its original columns.

    Parsing and cleaning are deliberately separate so the raw notebook can inspect
    source values before analytical decisions are applied.
    """
    frame = pd.read_csv(path, encoding="utf-8")
    validate_original_schema(frame)
    return frame


def load_category_mapping(path: Path = US_CATEGORIES_PATH) -> dict[int, str]:
    """Return a category-ID-to-title mapping from the YouTube API JSON file."""
    with path.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)

    mapping: dict[int, str] = {}
    for item in payload.get("items", []):
        try:
            category_id = int(item["id"])
            title = str(item["snippet"]["title"])
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError("Malformed category item in US_category_id.json") from exc
        mapping[category_id] = title
    return mapping

