"""Check the downloader with a local stand-in for the KaggleHub cache."""

from hashlib import sha256
from unittest.mock import Mock

import kagglehub
import pytest

from scripts import download_data
from src.config import ORIGINAL_COLUMNS, US_CATEGORIES_FILENAME, US_VIDEOS_FILENAME


def test_downloader_copies_only_missing_us_files_and_preserves_existing_bytes(
    tmp_path, monkeypatch
):
    cache = tmp_path / "cache"
    cache.mkdir()
    raw = tmp_path / "raw"
    csv_header = ",".join(ORIGINAL_COLUMNS)
    csv_row = ",".join(["sample"] * len(ORIGINAL_COLUMNS))
    files = {
        US_VIDEOS_FILENAME: f"{csv_header}\n{csv_row}\n".encode(),
        US_CATEGORIES_FILENAME: b'{"items":[{"id":"1","snippet":{"title":"Film"}}]}',
    }
    for name, contents in files.items():
        (cache / name).write_bytes(contents)
    (cache / "CAvideos.csv").write_text("unused", encoding="utf-8")
    manifest = {
        "handle": "datasnaek/youtube-new",
        "version": 115,
        "files": {
            name: {"size_bytes": len(contents), "sha256": sha256(contents).hexdigest()}
            for name, contents in files.items()
        },
    }
    monkeypatch.setattr(download_data, "load_dataset_manifest", lambda: manifest)
    download = Mock(return_value=str(cache))
    monkeypatch.setattr(kagglehub, "dataset_download", download)

    download_data.acquire_dataset(raw)
    download_data.acquire_dataset(raw)
    download.assert_called_once_with("datasnaek/youtube-new/versions/115")
    assert {path.name: path.read_bytes() for path in raw.iterdir()} == files

    csv = raw / US_VIDEOS_FILENAME
    altered = files[csv.name].replace(b"sample", b"change", 1)
    csv.write_bytes(altered)
    with pytest.raises(ValueError, match="SHA-256 does not match"):
        download_data.acquire_dataset(raw)
    assert csv.read_bytes() == altered
    assert download.call_count == 1
