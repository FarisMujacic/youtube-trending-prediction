# Experiment Log

Create one entry for every formal baseline, model comparison, tuning search, threshold selection, and final evaluation. Do not edit an old entry to make a later run look better; add a new entry and cross-reference it.

## Status key

- `PLANNED`: protocol recorded but not run
- `RUNNING`: execution started
- `COMPLETED`: output captured and checked
- `FAILED`: execution failed; preserve the reason
- `INVALIDATED`: completed run excluded for a documented methodological reason

## Entry template

### Experiment `[EXP-YYYY-NNN]` — Short descriptive name

| Field | Value |
|---|---|
| Status | `PLANNED` |
| Research question | RQ1 / RQ2 / RQ3 |
| Feature set | A / B / baseline-only |
| Dataset version | File checksums or derived-data version |
| Split definition | Path/version, boundary dates, purge, CV folds |
| Model | Estimator and implementation |
| Hyperparameters | Full explicit mapping, including defaults that matter |
| Preprocessing | Imputation, transforms, encoding, scaling, feature list/version |
| Random seed | `42` unless justified otherwise |
| Evaluation metrics | Selection metric(s), reporting metrics, threshold rule |
| Commit reference | Commit hash; use `uncommitted` only during exploration |

**Purpose and pre-run expectation**

State what this run tests. An expectation is not a result.

**Results**

Add only machine-generated, verified results with artifact paths. Mark unavailable fields `not run`; never invent placeholders that resemble scores.

**Observations**

Describe warnings, fold variability, errors, comparisons, and unexpected behavior.

**Limitations**

State what this run cannot establish and any protocol weakness.

**Decision / next action**

Record the consequence without using final-test information for development choices.

---

### EXP-2026-001 — Preliminary chronological validation

| Field | Value |
|---|---|
| Status | COMPLETED |
| Research questions | RQ1 and RQ2 |
| Feature sets | Constant-input baseline, A (12 candidates), B (23 candidates) |
| Dataset | Kaggle version 115. Modeling CSV SHA-256 `4cff7a83eb5ad5b01123c67a9fb61dafe4c0dbd713fa7d25d7aade55f29bfd39`. |
| Split | `data/interim/split_definition.csv`. SHA-256 `c8adede066b7e87de16703d7d713ea8bde8ee0c767fea0501beadc9389abed62`. Two six-day purges, 3,354 training rows, and 930 validation rows. |
| Estimators | `DummyClassifier(strategy="most_frequent")` and `LogisticRegression(max_iter=1000, random_state=42)` with scikit-learn 1.9.1 defaults (L-BFGS, C=1, L2, intercept). |
| Preprocessing | Training median or mode imputation, category/hour/weekday one-hot, log1p for lag and counts, numeric scaling. |
| Evaluation | Validation probabilities at threshold 0.5. Accuracy, positive precision/recall/F1, Average Precision, trapezoidal PR-AUC, ROC-AUC, balanced accuracy, specificity and confusion counts. |
| Commit reference | Uncommitted working tree based on `d97ffe4`. |

The Logistic Regression fits converged in 49 and 60 iterations for A and B. Validation Average Precision was 0.8465 and 0.8566. Balanced accuracy was 0.6155 and 0.6305. Specificity moved from 0.4696 to 0.4615. The majority baseline predicted class 1 for every validation row. The validation positive rate (73.44%) exceeds the training rate (58.26%), and the test period is reserved for final evaluation. [Metrics](../results/metrics/preliminary_validation_metrics.csv) · [Confusion counts](../results/metrics/preliminary_validation_confusion.csv) · [Consultation summary](PROGRESS_UPDATE.md)

## Development runs on 2026-12-27

All entries below address RQ1 and RQ2 using Kaggle 115 and the exact modeling and split fingerprints in EXP-2026-001. Working tree based on `e1fbf46`, uncommitted. Windows, Python 3.12.14, pandas 2.3.3, NumPy 2.5.5, scikit-learn 1.10.0, SciPy 1.18.1, joblib 1.6.0, matplotlib 3.11.2, seaborn 0.13.2. Seed 42. Use the [development protocol](METHODOLOGY.md#development-protocol-for-notebooks-05-and-06) for preprocessing, search spaces, budgets, timing and tie rules. All tables below report development results. Local artifact names are relative to `results/metrics/`.

### EXP-2026-002 — COMPLETED • Default validation

Fit the original 12/23 candidates (56/67 transformed columns) on 3,354 training videos, then predict 930 validation videos. Keep 314 purged and 989 test videos outside development. The original three results reproduced to four decimals with L-BFGS fixed explicitly. The forest uses 300 trees, unlimited depth, sqrt sampling and one worker. Boosting uses 100 stages, rate 0.1, depth 3 and full sampling. No initial class weighting.

| Model at 0.50 | AP | F1 | Balanced accuracy | ROC-AUC |
|---|---:|---:|---:|---:|
| Majority | 0.7344 | 0.8469 | 0.5000 | 0.5000 |
| Logistic Regression A | 0.8465 | 0.7796 | 0.6155 | 0.6829 |
| Logistic Regression B | 0.8566 | 0.8018 | 0.6305 | 0.7028 |
| Random Forest A | 0.8463 | 0.7533 | 0.6155 | 0.6762 |
| Random Forest B | 0.8746 | 0.7726 | 0.6209 | 0.7158 |
| Gradient Boosting A | 0.8411 | 0.7619 | 0.6141 | 0.6622 |
| Gradient Boosting B | 0.8686 | 0.7689 | 0.6054 | 0.7008 |

Engagement raised AP in all families. Specificity fell in all three at 0.50. See `development_model_comparison.csv` for full metrics and measured seconds, `development_confusion_matrices.csv` and `experiment_ab_comparison.csv` for counts and differences.

### EXP-2026-003 — COMPLETED • Feature comparison

Compare two fixed designs with six defaults over four training folds (48 fits). Mean AP across families changed by +0.00211 for A and −0.00050 for B. The smaller design qualified under DEC-DEV-004. Its inputs total 10/20 raw and 54/64 transformed columns on the full training block. See `feature_selection_summary.csv` and `selected_features.json`. Individual losses included Gradient Boosting B (0.8414 to 0.8396).

### EXP-2026-004 — COMPLETED • Matched training searches

Four folds, 72 candidate rows and 288 fits. Candidate zero is the project default on the reduced columns. Select by mean AP with mean F1 as tie-breaker. See `cross_validation_folds.csv`, `hyperparameter_search_results.csv` (all fold scores, timings and settings), `cross_validation_results.csv` (winners) and `best_hyperparameters.json`.

| Model | Candidate | Default AP | Selected AP ± SD | F1 at 0.50 ± SD |
|---|---:|---:|---:|---:|
| Logistic Regression A | 4 | 0.7693 | 0.7812 ± 0.0490 | 0.6918 ± 0.0266 |
| Logistic Regression B | 4 | 0.7928 | 0.8007 ± 0.0325 | 0.7072 ± 0.0172 |
| Random Forest A | 0 | 0.8414 | 0.8414 ± 0.0313 | 0.7978 ± 0.0124 |
| Random Forest B | 10 | 0.8407 | 0.8468 ± 0.0199 | 0.7708 ± 0.0150 |
| Gradient Boosting A | 8 | 0.8191 | 0.8293 ± 0.0338 | 0.7878 ± 0.0171 |
| Gradient Boosting B | 1 | 0.8396 | 0.8496 ± 0.0181 | 0.7989 ± 0.0170 |

Random Forest A retained its default. Gradient Boosting B had the highest mean AP. Its margin over Random Forest B was small compared with fold dispersion. These dependent periods do not establish a statistically significant lead. No failed fits, non-finite scores or convergence warnings occurred.

### EXP-2026-005 — COMPLETED • Validation thresholds and freeze

Retain the training fits and scan 101 cutoffs per learned model. The majority rule stays fixed. The grid increased balanced accuracy over 0.50 for all six. Moving Gradient Boosting B from 0.50 to 0.66 raised balanced accuracy from 0.5954 to 0.6829 but lowered F1 from 0.7760 to 0.6709. Rankings use the same probabilities at both thresholds.

| Validation model | Accuracy | Precision | Recall | Specificity | F1 | AP | PR-AUC | ROC-AUC | Balanced accuracy |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Majority | 0.7344 | 0.7344 | 1.0000 | 0.0000 | 0.8469 | 0.7344 | 0.8672 | 0.5000 | 0.5000 |
| Logistic Regression A | 0.6656 | 0.8370 | 0.6764 | 0.6356 | 0.7482 | 0.8456 | 0.8452 | 0.6792 | 0.6560 |
| Logistic Regression B | 0.6720 | 0.8375 | 0.6867 | 0.6316 | 0.7546 | 0.8570 | 0.8566 | 0.7022 | 0.6591 |
| Random Forest A | 0.6409 | 0.8442 | 0.6266 | 0.6802 | 0.7193 | 0.8499 | 0.8503 | 0.6818 | 0.6534 |
| Random Forest B | 0.6183 | 0.8868 | 0.5505 | 0.8057 | 0.6793 | 0.8748 | 0.8745 | 0.7163 | 0.6781 |
| Gradient Boosting A | 0.6419 | 0.8340 | 0.6398 | 0.6478 | 0.7241 | 0.8438 | 0.8435 | 0.6632 | 0.6438 |
| Gradient Boosting B | 0.6140 | 0.8971 | 0.5359 | 0.8300 | 0.6709 | 0.8683 | 0.8681 | 0.6997 | 0.6829 |

AP denotes Average Precision and PR-AUC uses trapezoidal integration. The majority rule achieves high F1 at zero specificity. Every A model improves AP over the baseline but none improves both AP and F1. Engagement raises AP in all three pairs, while F1 rises only for Logistic Regression. Comparisons with EXP-2026-002 combine feature, parameter and cutoff changes. Validation informed the cutoffs, so retain the independent test for Notebook 07.

See `validation_threshold_curves.csv`, `threshold_selection.csv`, `tuned_validation_results.csv`, `tuned_validation_ab_comparison.csv` and the [frozen configurations](../configs/frozen_model_configurations.json). The [handoff](MODEL_DEVELOPMENT_HANDOFF.md) records thresholds and final fitting.

**Reproduction check.** A second clean-kernel execution of 05–06 reproduced all candidate fold scores, selections and thresholds. Independent training-only reconstruction from the frozen JSON reproduced each validation confusion matrix and all nine scores per learned model. Timing columns vary by run. All 66 synthetic and configuration tests passed. The version-115 split and modeling file hashes still match EXP-2026-001.

# EXP-FINAL-001 — Frozen final evaluation (27 December 2026)

After manifest verification, 66 baseline tests, split/purge checks, frozen-config validation, first-day allowlist review, and synthetic evaluation checks, the final test was opened once. All seven configurations were fit on train only (3,354); validation, purged and test rows were excluded. Aggregate results are in `results/metrics/final/`. No post-test tuning occurred. Best learned balanced accuracy: Gradient Boosting B, 0.6303. Best learned F1 and AP: Logistic Regression B, 0.7558 and 0.8736. Permutation importance uses validation only; final-test error analysis is descriptive.

