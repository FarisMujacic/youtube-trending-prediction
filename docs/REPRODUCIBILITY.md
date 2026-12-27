# Reproducibility

Use Python 3.11+, install `pip install -e ".[notebook,test]"`, then run `python -m scripts.download_data`. The downloader verifies version 115 against `data/dataset_manifest.json`. Execute notebooks 01–04 in order to regenerate ignored processed data and the split. Frozen features, parameters, and thresholds are tracked in `configs/`.

Run `python -m scripts.run_final_evaluation` after verifying the frozen protocol. It fits on 3,354 training videos only, evaluates 989 test videos, and writes aggregate tables/figures under `results/`. Validation (930) is used for repeated permutation importance; test errors are descriptive only. Purged rows (314) never enter fitting or scoring. Run `python -m pytest -q`. Randomized operations use seed 42.

Do not rerun final evaluation to select features, parameters, thresholds, or conclusions. Raw data, processed rows, fitted models, and row-level predictions remain ignored.
