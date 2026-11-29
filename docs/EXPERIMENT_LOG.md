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

No experiments have been run at repository initialization.

