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

