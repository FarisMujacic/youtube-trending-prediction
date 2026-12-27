# From development to the single final evaluation

**Scope.** Notebooks 05 and 06 end with validation. No final test results are available. Use the [frozen configuration](../configs/frozen_model_configurations.json) and [feature lists](../configs/selected_features.json) for Notebook 07. The configuration includes the values below, the training transformation groups, seed, thresholds and development scores. It contains no video records or fitted estimators.

## Reproduce on Windows

In PowerShell at the repository root, use an existing project environment or create one with Python 3.12. The following commands use the environment directly, so activation is optional.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e ".[notebook,test]" "numpy==2.5.5" "pandas==2.3.3" "scipy==1.18.1" "scikit-learn==1.10.0" "joblib==1.6.0"
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -m scripts.download_data
.\.venv\Scripts\python.exe -m ipykernel install --prefix .venv --name youtube-trending-prediction
$env:JUPYTER_PATH = "$PWD\.venv\share\jupyter"
.\.venv\Scripts\python.exe -m jupyter lab
```

Run 01–04 in order if inputs are absent. Use the environment kernel. Confirm Kaggle version 115 with the manifest and match both SHA-256 fingerprints in [EXP-2026-001](EXPERIMENT_LOG.md). Line endings may differ on other platforms. Investigate any difference before proceeding. Never replace an inconsistent split. To reproduce development, restart and run all cells in 05 then 06 separately. Compare the two JSON files in `results/metrics/` with `configs/`. Local reruns leave the reviewed files untouched. Execution times vary. For evaluation alone, skip 05–06.

## Population and inputs

Use the same one-row-per-video modeling base. Day 0 is the first observed Trending date. The first-ever date is unknown. Class 1 requires at least five distinct Trending dates on days 0–6 inclusive with reliable coverage. A missing collection date leaves coverage unknown. Never add later observations, identifiers, raw text, channel, URLs, labels, window counts, split dates or outcome summaries to the predictors.

- **A, 10 raw → 54 transformed.** `category_id`, `title_length`, `title_uppercase_ratio`, `title_exclamation_count`, `title_question_count`, `description_length`, `tag_count`, `publication_hour`, `publication_weekday`, `publication_lag_days`.
- **B, 20 raw → 64 transformed.** All of A plus `views`, `likes`, `dislikes`, `comment_count`, `like_to_view_ratio`, `dislike_to_view_ratio`, `comment_to_view_ratio`, `approval_ratio`, `ratings_disabled`, `comments_disabled`.
- Use the first observed row for every count. Derive UTC date lag, mask disabled measurements and undefined ratios, and keep availability flags. Training had 18 disabled ratings, 55 disabled comments and 63 missing description lengths. Impute numeric medians, apply log1p to lag and four counts, then standardize numeric inputs. Impute category, hour and weekday by mode and one-hot encode with unknown levels ignored. The reported widths are from the full training fit. Fold vocabularies can differ.

## Decisions to carry forward

Use seed 42, L2 Logistic Regression with L-BFGS and 1,000 maximum iterations, one forest worker and the project factories. The adapter uses reciprocal regularization strength when the installed estimator accepts alpha. Split and leaf denote minimum sample counts. The baseline uses `DummyClassifier(strategy="most_frequent")` with one constant column.

| Model | Selected parameters | Cutoff |
|---|---|---:|
| Logistic Regression A | C 0.1, balanced | 0.47 |
| Logistic Regression B | C 0.1, balanced | 0.49 |
| Random Forest A | 300 trees, unlimited depth, split 2, leaf 1, sqrt, unweighted | 0.60 |
| Random Forest B | 300 trees, depth 20, split 2, leaf 2, sqrt, balanced | 0.62 |
| Gradient Boosting A | 100 trees, rate 0.05, depth 3, split 5, leaf 1, subsample 0.8 | 0.61 |
| Gradient Boosting B | 200 trees, rate 0.01, depth 4, split 2, leaf 4, subsample 0.8 | 0.66 |

Four purged training folds selected features and hyperparameters by AP. Validation selected thresholds by balanced accuracy. See the [protocol](METHODOLOGY.md#development-protocol-for-notebooks-05-and-06) and [experiment log](EXPERIMENT_LOG.md) for the two fixed feature designs, tie rules, per-model scores and limitations. The validation AP values for A/B were 0.8456/0.8570 for Logistic Regression, 0.8499/0.8748 for Random Forest and 0.8438/0.8683 for Gradient Boosting. These are development checks only.

## Construct and fit before opening the test period

Fit every model on the original 3,354 training videos only (2017-11-15 through 2018-02-09). Keep the 930 validation videos (2018-02-16 through 2018-03-22) out of fitting to preserve the score scale used for choosing cutoffs. The two six-day gaps exclude 314 videos. Rebuild all six configurations and the baseline, even if one has the highest development AP.

```python
import numpy as np
from threadpoolctl import threadpool_limits
from src.config import TARGET_COLUMN
from src.development import development_rows
from src.freezing import frozen_pipeline, load_frozen
from src.models import default_classifiers

config = load_frozen()
train = development_rows("train")
y = train[TARGET_COLUMN]
fitted = {}
with threadpool_limits(limits=1):
    baseline = default_classifiers()["dummy_most_frequent"].fit(np.zeros((len(y), 1)), y)
    for name, entry in config["models"].items():
        pipe, columns, cutoff = frozen_pipeline(config, name)
        pipe.fit(train[columns], y)
        width = len(pipe["preprocess"].get_feature_names_out())
        assert width == config["transformed_counts"][entry["experiment"]]
        fitted[name] = (pipe, columns, cutoff)
```

## Notebook 07 checklist

1. Verify the map using `assert_valid_splits`, cutoff dates, unique IDs and disjoint cohorts. Confirm every preceding day-6 outcome predates the next period. Keep the development loader restricted to training and validation.
2. Once the freeze and fits are verified, open the 989 held-out records from 2018-03-29 through 2018-06-08 **once** in Notebook 07. Match by video ID and first observed date, require one row per video and verify that the source date is the first observed date. Check test class coverage at that point. Apply `add_engagement_features(add_metadata_features(rows))` once. Never refit preprocessing.
3. Use `positive_probability(pipe, frame[columns])` from `src.development`. Predict 1 for scores greater than or equal to the saved cutoff. Use the baseline's hard predictions and constant scores on a zero column. Save scores and predictions in a local ignored location for interpretation.
4. Pass scores and the frozen threshold to `binary_classification_metrics`. Report both class recalls, accuracy, balanced accuracy, precision, F1, Average Precision, trapezoidal PR-AUC, ROC-AUC, ROC and PR curves, and confusion counts. Use `paired_differences` with the same row names to calculate B minus A. Log the run and answer RQ1 and RQ2 without revising choices.
5. Notebook 08 should reuse fitted objects, transformed column names and saved predictions for coefficients, permutation importance and error analysis. Discuss correlated predictors, temporal drift and association without causal claims. Keep final assessment outputs separate from development files.
