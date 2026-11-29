"""Acquire the pinned US data. Run with `python -m scripts.download_data`."""

from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory

from src.config import RAW_DATA_DIR, US_CATEGORIES_FILENAME, US_VIDEOS_FILENAME
from src.data_loader import (
    load_category_mapping,
    load_dataset_manifest,
    load_us_videos,
    verify_file_fingerprint,
)


def acquire_dataset(raw_dir: Path = RAW_DATA_DIR) -> None:
    """Verify existing files and copy only missing US files from KaggleHub."""
    manifest = load_dataset_manifest()
    handle = f"{manifest['handle']}/versions/{manifest['version']}"
    filenames = (US_VIDEOS_FILENAME, US_CATEGORIES_FILENAME)
    missing = []
    for name in filenames:
        destination = raw_dir / name
        if destination.exists():
            try:
                verify_file_fingerprint(destination, manifest["files"][name])
            except ValueError as exc:
                raise ValueError(f"{exc} Move the existing file aside and rerun.") from exc
        else:
            missing.append(name)

    if missing:
        import kagglehub

        cache_dir = Path(kagglehub.dataset_download(handle))
        raw_dir.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=raw_dir) as temp_dir:
            staging = Path(temp_dir)
            for name in missing:
                copyfile(cache_dir / name, staging / name)
                verify_file_fingerprint(staging / name, manifest["files"][name])

            def staged_or_existing(name: str) -> Path:
                return (staging if name in missing else raw_dir) / name

            load_us_videos(staged_or_existing(US_VIDEOS_FILENAME))
            load_category_mapping(staged_or_existing(US_CATEGORIES_FILENAME))
            for name in missing:
                destination = raw_dir / name
                if destination.exists():
                    verify_file_fingerprint(destination, manifest["files"][name])
                else:
                    (staging / name).replace(destination)
        print(f"Copied {', '.join(missing)} from {handle}.")
    else:
        load_us_videos(raw_dir / US_VIDEOS_FILENAME)
        load_category_mapping(raw_dir / US_CATEGORIES_FILENAME)
        print(f"Verified existing US files for {handle}. KaggleHub was not called.")

    print(f"Verified dataset directory: {raw_dir}")


if __name__ == "__main__":
    try:
        acquire_dataset()
    except (OSError, ValueError) as error:
        raise SystemExit(f"Dataset acquisition failed: {error}") from error
