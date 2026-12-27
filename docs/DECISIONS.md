# Methodological Decision Log

Record choices that affect the study population, target, features, splits, validation, metrics, interpretation, or reproducibility. Never rewrite history; supersede an entry with a later decision.

## Template

### Decision `[DEC-YYYY-NNN]` — Title

- **Status:** Proposed / Accepted / Superseded
- **Context:** What evidence or constraint requires a decision?
- **Options considered:** List credible alternatives.
- **Decision:** State the selected rule precisely.
- **Justification:** Explain why it best fits the research question and evidence.
- **Consequences:** Describe benefits, risks, exclusions, and files affected.
- **Evidence:** Link notebook cells, tables, tests, issues, or references.
- **Date and commit:** Use ISO date and commit hash when accepted.
- **Supersedes / superseded by:** Entry ID or `None`.

## Initialization decisions

### Decision `DEC-INIT-001` — Seven-calendar-day target safeguards

- **Status:** Accepted from the project specification and checked against the approved pitch.
- **Context:** Daily observations can repeat and collection dates can be missing.
- **Options considered:** Count all appearances; count first seven rows; count distinct dates in day 0–6.
- **Decision:** Count distinct dates only from first observed date through six calendar days later; assign a target only when all seven dataset-wide collection dates are reliable; flag earliest-date videos as potentially left-censored.
- **Justification:** This follows the approved target semantics and prevents missing dates or later appearances from changing labels.
- **Consequences:** Some videos are excluded; `src/target.py` retains audit fields.
- **Evidence:** `tests/test_target.py`; project specification supplied at initialization.
- **Date and commit:** Repository initialization; uncommitted.
- **Supersedes / superseded by:** None.

### Decision `DEC-INIT-002` — Controlled feature-set comparison

- **Status:** Accepted from project specification.
- **Context:** The original contribution is the incremental value of first-day engagement.
- **Options considered:** Different models/splits for each set; one controlled ablation.
- **Decision:** Experiment B is exactly Experiment A metadata plus engagement candidates; all other protocol elements are shared.
- **Justification:** Isolates the feature-set change as far as a predictive observational comparison allows.
- **Consequences:** Allowlists are centralized in `src/config.py`; tuning budgets and splits must match.
- **Evidence:** `tests/test_features.py`; project specification.
- **Date and commit:** Repository initialization; uncommitted.
- **Supersedes / superseded by:** None.

### Decision `DEC-INIT-003` — Chronological purged evaluation

- **Status:** Accepted from project specification.
- **Context:** Random mixing is optimistic and target windows extend six days into the future.
- **Options considered:** Random stratification; chronological split without gap; chronological split with purge.
- **Decision:** Split by whole first-observed dates, purge at least six calendar days between adjacent partitions, and use time-aware development folds.
- **Justification:** Preserves prediction order and prevents target-window overlap.
- **Consequences:** Realized proportions may differ from 60/20/20 and purged videos are unused.
- **Evidence:** `tests/test_splitting.py`; project specification.
- **Date and commit:** Repository initialization; uncommitted.
- **Supersedes / superseded by:** None.

### Decision `DEC-INIT-004` — Precision-recall metrics

- **Status:** Accepted during the pre-commit audit.
- **Context:** The approved pitch names PR-AUC. The starter previously returned Average Precision only.
- **Decision:** Report trapezoidal PR-AUC as its own metric, alongside the existing primary positive-class F1 and Average Precision.
- **Evidence:** [Project pitch, slide 7](project_pitch.pdf#page=7) and `tests/test_evaluation.py`.
- **Date and commit:** Pre-commit audit. Uncommitted.

## Decisions for Kaggle version 115

### Decision `DEC-DATA-001` — Usable observation keys

Trim surrounding whitespace from IDs and require an 11-character ID matching `[A-Za-z0-9_-]{11}` and a parsed Trending date. Version 115 had zero invalid keys. The format check cannot establish whether a video still exists. Keep observed membership for rows flagged as removed or in error (23 raw rows across four videos). Those flags do not invalidate their historical video-date keys and are excluded from the feature allowlists. Keep high engagement values and missing descriptions for later fold-local preprocessing. Evidence is in [Notebook 02](../notebooks/02_exploratory_data_analysis.ipynb).

### Decision `DEC-DATA-002` — Repeated video dates

Remove 48 exact copies and keep the first remaining source row for each repeated video-date pair. This removes two additional rows. Both conflicts occur on May 15, 2018. One pair differs in likes on a later appearance, and the other differs in views and likes on its first observed date. Source order provides a reproducible representative without interpreting the larger counter as a later or more reliable snapshot. Both pairs still contribute one observed date each. No conflicting record supplies predictors for an eligible video because the first-day conflict lies on the suspected partial date. Notebook 03 checks this explicitly. Evidence is in [Notebook 02](../notebooks/02_exploratory_data_analysis.ipynb).

### Decision `DEC-DATA-003` — Primary collection coverage and censoring

Treat absent dates and present days with fewer than 95% of the median distinct valid video count on present dates as unreliable for primary labels. The median is 200, so the threshold is 190. May 15 has 149 distinct videos in 199 source rows. All other present days have 196–200 distinct videos. This screen isolates the clear shortfall while retaining near-typical days whose small deviations have no proven cause. Present-day coverage above the threshold is still an assumption.

Withhold labels for all day-0 through day-6 windows crossing an unreliable date or ending after the collection ends. Exclude videos first observed on the dataset's first collection date as potentially left-censored. Preserve records on unreliable dates when finding first observed dates. The coverage and censoring flags affect eligibility even when five distinct appearances are already visible. Missing dates affect 360 videos, the suspected partial date affects 128, and left and right censoring affect 200 and 76 respectively. In version 115 these four groups are disjoint. The earliest-known date remains a historical reference. Discuss sensitivity to stricter date coverage and to left censoring after gaps before finalizing modeling. Evidence is in [Notebook 03](../notebooks/03_data_preprocessing.ipynb).

## Preliminary development decisions

### Decision `DEC-DEV-001` — Whole-date cutoffs by cumulative videos

The initial 60/20/20 rule by distinct date count sent 4,185 of 5,587 videos to training. Use the nearest whole-date boundaries to 60% and 80% of cumulative **video** counts, with earlier dates breaking ties. Keep the six calendar dates immediately after each cutoff out of all partitions. This chooses February 9 and March 22, 2018, as cutoffs. Save one ID/date mapping and reuse it for A and B. The earliest next-partition first date is one calendar day after the preceding partition's latest target-window end. [Split summary](PROGRESS_UPDATE.md#shared-chronological-split)

### Decision `DEC-DEV-002` — Calendar lag and comparable candidate preprocessing

Use UTC date differences for publication lag and keep unavailable descriptions missing. Retain the midnight-based hours value as a diagnostic outside the allowlists. Keep all initial candidates for this comparison, including weekend and the availability flags. Use training medians for numeric inputs, the training mode and one-hot encoding for category, hour and weekday, log1p for lag and the four skewed counts, and numeric scaling for Logistic Regression. The shared metadata transforms are identical in A and B. Notebook 04 checks this directly. Train on the original class distribution. [Feature notebook](../notebooks/04_feature_engineering.ipynb)

### Decision `DEC-DEV-003` — Fixed preliminary validation threshold

Fit the majority baseline and two untuned Logistic Regression pipelines, and apply threshold 0.5 to the positive-class probability. Review specificity and balanced accuracy alongside positive-class F1 because the training majority is positive. Report Average Precision separately from trapezoidal PR-AUC. The validation block provides the only model scores for this phase. [Model notebook](../notebooks/05_model_development.ipynb)

## Decisions still required from evidence

- Sensitivity to alternative coverage rules or stronger left-censoring assumptions.

## Frozen development decisions

Accepted for this development run on 2026-12-27, working tree based on `e1fbf46`. See the [protocol and search spaces](METHODOLOGY.md#development-protocol-for-notebooks-05-and-06) and [experiment log](EXPERIMENT_LOG.md).

### DEC-DEV-004 — Paired feature reduction

Notebook 04 found training Spearman correlations of 0.924 for title length and word count and 0.970 for like rate and engagement rate. Weekday determines weekend on valid dates. Compare fixed lists to avoid fitting a pooled correlation filter. Omit word count and weekend from both experiments and aggregate engagement rate from B. Across the three default families, mean training CV AP moved from 0.80783 to 0.80993 for A and 0.82486 to 0.82435 for B. Both meet the 0.002 tolerance. Some individual models lost AP. This joint comparison cannot attribute the change to a single removal. Keep the transforms from DEC-DEV-002 and preserve the original candidates for Notebook 05. The [freeze](../configs/selected_features.json) governs later fits.

### DEC-DEV-005 — Training folds and matched search

Four expanding validations provide multiple periods with both classes while keeping at least 480 training videos in the first fit. Apply the six-calendar-day exclusion to each boundary. Choose by mean AP, then F1 at 0.50, then the earlier candidate. This isolates ranking from later threshold choice. Retain all six winners including the Random Forest A reference. Class weights are training-fold parameters. Use no resampling or calibration.

### DEC-DEV-006 — Validation cutoff and final fitting

The validation positive share rose from 58.26% in training to 73.44%. Keep F1 and AP as primary reported measures and optimize cutoffs for equal weighting of positive and negative recall. Use the fixed 101-point grid and tie rules in the protocol. This supersedes DEC-DEV-003 for selected models only. Freeze training-only fitting for every final pipeline and the majority rule. Adding validation to fitting could change the score scale after cutoff selection. Keep validation and the purges out of all final fits. Evaluation remains a separate task.

# DEC-FINAL-001 — Locked evaluation and interpretation partitions

Final configurations and thresholds remain exactly those in `configs/frozen_model_configurations.json`. Models are refit on train only and scored once on test. Repeated permutation importance uses the predefined validation holdout with AP and seed 42; final-test errors may be summarized descriptively but cannot guide development. Track aggregate tables/figures, not fitted models or row-level predictions.

