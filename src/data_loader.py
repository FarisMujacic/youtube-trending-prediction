"""Dataset loading and schema validation utilities."""

from __future__ import annotations

import json
from hashlib import file_digest
from pathlib import Path

import pandas as pd

from src.config import (
    DATASET_MANIFEST_PATH,
    ORIGINAL_COLUMNS,
    RAW_DATA_DIR,
    US_CATEGORIES_PATH,
    US_VIDEOS_PATH,
)


def load_dataset_manifest() -> dict:
    """Read the version and expected fingerprints of the two source files."""
    with DATASET_MANIFEST_PATH.open(encoding="utf-8") as handle:
        return json.load(handle)


def verify_file_fingerprint(path: Path, expected: dict) -> None:
    """Check file size and SHA-256 against the recorded Kaggle artifact."""
    size = path.stat().st_size
    if size != expected["size_bytes"]:
        raise ValueError(f"{path}: expected {expected['size_bytes']} bytes, found {size}.")
    with path.open("rb") as handle:
        digest = file_digest(handle, "sha256").hexdigest()
    if digest != expected["sha256"]:
        raise ValueError(f"{path}: SHA-256 does not match the dataset manifest.")


def verify_dataset_integrity(directory: Path = RAW_DATA_DIR) -> None:
    """Verify the local US files against the pinned manifest."""
    for name, fingerprint in load_dataset_manifest()["files"].items():
        verify_file_fingerprint(directory / name, fingerprint)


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
    if frame.empty:
        raise ValueError(f"{path}: no observations found.")
    return frame


def load_category_mapping(path: Path = US_CATEGORIES_PATH) -> dict[int, str]:
    """Return a category-ID-to-title mapping from the YouTube API JSON file."""
    with path.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)

    items = payload.get("items") if isinstance(payload, dict) else None
    if not isinstance(items, list) or not items:
        raise ValueError(f"{path}: expected a nonempty JSON items list.")

    mapping: dict[int, str] = {}
    for item in items:
        try:
            category_id = int(item["id"])
            title = item["snippet"]["title"]
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"{path}: malformed category item.") from exc
        if not isinstance(title, str) or not title.strip() or category_id in mapping:
            raise ValueError(f"{path}: duplicate category ID or invalid category title.")
        mapping[category_id] = title
    return mapping

