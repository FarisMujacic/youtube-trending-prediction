# Sequential Project Plan

This roadmap follows the [approved EE418 pitch](project_pitch.pdf) and the technical dependencies. After the initial raw EDA, Phase 4 produces labels and Phase 6 freezes splits. Return to the training-only parts of Phases 3 and 5 before model development.

## Phase 1 — Project Setup and Data Acquisition

**Objective:** establish a reproducible environment and obtain the immutable US source files.

**Required inputs:** repository scaffold, Kaggle dataset page, current dataset terms, Python 3.11+.

**Tasks:** activate the project environment, install dependencies, and run tests. Use `python -m scripts.download_data` to install the pinned US files and verify them against the dataset manifest. Consult Kaggle for the source terms and record environment versions for research runs.

**Methodological decisions:** source version; checksum algorithm; artifact naming/versioning; whether the exact source can legally be redistributed (default: do not redistribute).

**Files/notebooks:** `README.md`, `requirements.txt`, `pyproject.toml`, `data/README.md`, `src/config.py`, `01_data_understanding.ipynb`.

**Expected outputs:** working kernel, local raw files, provenance/checksum record, successful initialization tests.

**Completion criteria:** a second team member can recreate the environment. The CSV has the expected 16 columns and the category JSON has the expected item structure. Both raw files remain unmodified and ignored by Git.

**Dependencies:** none.

## Phase 2 — Data Understanding

**Objective:** establish the dataset's actual structure, observation unit, quality, and collection calendar before cleaning.

**Required inputs:** verified raw CSV/JSON and provenance record.

**Tasks:** compute shape/dtypes/columns; count unique videos; profile missing values and invalid IDs; separate exact duplicates from video-date duplicates; inspect conflicting duplicate fields; measure temporal coverage and per-date record/video/category counts; inspect category mapping coverage; flag suspiciously incomplete dates; record raw examples without modifying source data.

**Methodological decisions:** valid identifier criteria; evidence-based daily completeness criteria; how to represent category mapping gaps; which anomalies require exclusion versus flags.

**Files/notebooks:** `01_data_understanding.ipynb`, `data/README.md`, `DATA_DICTIONARY.md`, `DECISIONS.md`.

**Expected outputs:** reproducible profiling tables, collection-calendar candidate, anomaly/duplicate report, updated dictionary.

**Completion criteria:** row-versus-video distinction is demonstrated; all original fields/formats are described; actual counts/date coverage are computed; incomplete dates and duplicate conflicts are understood well enough to propose cleaning rules.

**Dependencies:** Phase 1.

## Phase 3 — Exploratory Data Analysis

**Objective:** understand meaningful distributions and relationships while separating raw profiling from model selection.

**Required inputs:** Phase 2 quality audit; for target-informed sections, the Phase 4 eligible targets and Phase 6 training partition.

**Tasks:** profile raw category and engagement distributions and anomalies. After labeling and splitting, use training rows to examine persistence, target balance, category patterns, and feature relationships. Explain what every important plot shows, why it matters, and its limitations.

**Methodological decisions:** robust/log axes versus transformed features; handling extreme but plausible values; which comparisons are descriptive; multiplicity and overinterpretation limits.

**Files/notebooks:** `02_exploratory_data_analysis.ipynb`, `results/figures/`, `DECISIONS.md`.

**Expected outputs:** reproducible figures/tables, concise written implications, questions for cleaning/features—not finalized test-driven choices.

**Completion criteria:** no plot lacks interpretation; target-informed exploration excludes validation/test data as required; outliers and skew are quantified; findings are traceable to code.

**Dependencies:** Phase 2; target-aware EDA additionally depends on Phases 4 and 6.

## Phase 4 — Data Cleaning and Target Construction

**Objective:** construct a reliable one-row-per-video outcome using exactly the seven-calendar-day definition.

**Required inputs:** raw observations, reliable collection calendar, identifier and duplicate findings.

**Tasks:** parse Trending dates with `%y.%d.%m`; parse publication timestamps as UTC; handle invalid IDs; apply documented video-date duplicate resolution; determine first observed date; create day 0–6 window; count distinct in-window dates; invalidate missing/unreliable collection windows; inspect left/right censoring; retain first-day source row; save audit fields; run synthetic tests.

**Methodological decisions:** duplicate conflict resolution; partial-day reliability threshold; conservative left-censoring exclusion; handling removed/error videos and invalid publication times; derived-data version.

**Files/notebooks:** `src/target.py`, `03_data_preprocessing.ipynb`, `tests/test_target.py`, `DATA_DICTIONARY.md`, `DECISIONS.md`.

**Expected outputs:** collection calendar, target audit table, eligible modeling base table, exclusion counts/reasons, passing target tests.

**Completion criteria:** one row per valid unique video; five/nonconsecutive/duplicate/out-of-window cases behave correctly; missing days never imply absence; counts reconcile from daily observations; exclusion rules are documented.

**Dependencies:** Phase 2.

## Phase 5 — Feature Engineering and Preprocessing

**Objective:** create comparable, explainable Experiment A and B feature definitions without leakage.

**Required inputs:** eligible first-day table for deterministic features and frozen training assignments for all data-driven decisions.

**Tasks:** engineer title/description/tag/time metadata; retain category; derive first-day raw engagement and safe ratios; set disabled measurements to missing and preserve indicators; inspect missingness/skew/redundancy/imbalance on training data; decide log transforms; define categorical/numeric groups; create `ColumnTransformer` and `Pipeline`; finalize explicit allowlists.

**Methodological decisions:** exact text counting conventions; UTC time interpretation; transformation of counts/time; imputation/scaling/encoding; redundancy removals; class weighting or fold-local resampling if justified.

**Files/notebooks:** `src/config.py`, `src/features.py`, `src/preprocessing.py`, `04_feature_engineering.ipynb`, `tests/test_features.py`, `DATA_DICTIONARY.md`.

**Expected outputs:** validated A/B matrices or pipelines, feature dictionary, missingness strategy, leakage audit.

**Completion criteria:** B equals A plus engagement; every predictor is available on first observed day; learned preprocessing fits only within training; identifiers/future/target fields are rejected; feature tests pass.

**Dependencies:** Phase 4; training-only feature decisions also depend on Phase 6.

## Phase 6 — Validation Strategy

**Objective:** freeze fair chronological train/validation/test sets and development folds.

**Required inputs:** eligible video IDs, first observed dates, targets, seven-day window length.

**Tasks:** use whole-date cutoffs nearest to 60% and 80% cumulative video counts before purging. Keep date cohorts together and label gaps of at least six calendar days as purged. Check partition sizes and development class coverage. Verify ID disjointness and target-window boundaries, define time-aware folds, and save one split definition for both experiments. Check test class coverage in Phase 9.

**Methodological decisions:** final cut dates and realized proportions; purge length if collection gaps require more than six days; fold structure; treatment of concept drift and rare classes.

**Files:** `04_feature_engineering.ipynb`, `src/splitting.py`, `tests/test_splitting.py`, `METHODOLOGY.md`, and `DECISIONS.md`. The notebook saves assignments to `data/interim/split_definition.csv`.

**Expected outputs:** immutable split map, boundary/class diagnostics, time-aware fold plan.

**Completion criteria:** no video crosses partitions; earlier target windows end before later periods; same dates stay together; test labels are not used for selection; split can be reproduced exactly.

**Dependencies:** Phase 4.

## Phase 7 — Model Development

**Completed.** Notebook 05 compares seven default fits using the original candidates. See EXP-2026-002 in the [experiment log](EXPERIMENT_LOG.md).

**Objective:** build the baseline and six untuned model-feature combinations under a common protocol.

**Required inputs:** frozen development splits, preprocessing pipelines, A/B allowlists, evaluation schema.

**Tasks:** fit most-frequent baseline (optionally class-prior probability); fit Logistic Regression, Random Forest, and Gradient Boosting for A and B; begin with reasonable defaults; capture runtime/warnings; compute development metrics consistently; compare with baseline; log every run.

**Methodological decisions:** estimator-compatible data representation; class-weight defaults; probability calibration need; common threshold before tuning; failure-handling protocol.

**Files/notebooks:** `src/models.py`, `src/evaluation.py`, `05_model_development.ipynb`, `EXPERIMENT_LOG.md`.

**Expected outputs:** baseline and six comparable development results, fitted development artifacts where useful, documented observations.

**Completion criteria:** all combinations use identical eligible rows and partitions; pipelines fit cleanly; no final-test selection occurs; model roles and limitations are explained.

**Dependencies:** Phases 5 and 6.

## Phase 8 — Hyperparameter Tuning

**Completed.** Notebook 06 finalizes the feature lists and training folds from Phases 5–6, runs the matched searches and freezes validation cutoffs. Phase 9 begins with the [handoff](MODEL_DEVELOPMENT_HANDOFF.md).

**Objective:** select defensible configurations and thresholds with limited, time-aware search.

**Required inputs:** Phase 7 defaults, development folds, computational budget, primary metrics.

**Tasks:** predefine compact model-specific spaces; use time-aware search; record preprocessing, parameters, seed, folds, metrics, and runtime; compare tuned/default behavior; assess fold variability; select threshold and model without test data; freeze choices.

**Methodological decisions:** search method/budget; selection metric and tie-breaker; threshold objective; class-weight candidates; whether model calibration is justified.

**Files/notebooks:** `06_hyperparameter_tuning.ipynb`, `EXPERIMENT_LOG.md`, `DECISIONS.md`, `results/metrics/`.

**Expected outputs:** a frozen configuration and threshold for each model-feature combination, full search record, and selection rationale.

**Completion criteria:** searches respect temporal order and comparable effort; defaults remain visible; seeds/hyperparameters are reproducible; final test remains untouched.

**Dependencies:** Phase 7.

## Phase 9 — Model Evaluation

**Objective:** perform one fair final assessment and directly quantify the engagement contribution.

**Required inputs:** frozen model/preprocessing/threshold selections and untouched test partition.

**Tasks:** evaluate the frozen baseline and all six model-feature combinations using the recorded final fit procedure. Generate positive-class scores and fixed predictions. Report accuracy, precision, recall, F1, Average Precision, trapezoidal PR-AUC, ROC-AUC, PR curves, and confusion matrices. Compare A and B within each model family and examine class imbalance and both error types.

**Methodological decisions:** uncertainty method compatible with time dependence; reporting precision; treatment of any execution failure without post-test tuning.

**Files/notebooks:** `src/evaluation.py`, `07_model_evaluation.ipynb`, `results/metrics/`, `results/figures/`, `EXPERIMENT_LOG.md`.

**Expected outputs:** consistent final tables/figures and factual answer to RQ1/RQ2.

**Completion criteria:** every number is generated and traceable; test is evaluated only after freezing; F1/AP lead the justified interpretation; A/B differs only by features; negative findings are reported honestly.

**Dependencies:** Phase 8.

## Phase 10 — Model Interpretation

**Objective:** explain model behavior, feature contributions, and common errors without causal claims.

**Required inputs:** finalized models, preprocessing, held-out predictions, feature names, error records.

**Tasks:** inspect standardized logistic coefficients; use held-out permutation importance where appropriate; use tree importance only with caveats; group correlated signals; compare A/B contribution patterns; inspect representative false positives/negatives by category/time; test stability across folds or subsets where feasible.

**Methodological decisions:** interpretation dataset and metric; grouping one-hot levels; correlation caveats; privacy/respectful presentation of video examples.

**Files/notebooks:** `08_model_interpretation.ipynb`, `results/figures/`, `DECISIONS.md`.

**Expected outputs:** importance plots/tables, error taxonomy, cautious answer to RQ3.

**Completion criteria:** interpretations match preprocessing and model scale; correlated features are acknowledged; engagement contribution is compared; no predictive association is described as causal.

**Dependencies:** Phase 9.

## Phase 11 — Reporting and Reproducibility

**Objective:** deliver a coherent, auditable academic project that another person can rerun.

**Required inputs:** completed notebooks, logs, decisions, results, interpretations, literature notes.

**Tasks:** update methodology to actual choices; synthesize report and presentation; add verified related work; explain limitations/future work; remove stale TODO claims; run notebooks/code from a clean environment; validate links/notebooks/tests; check figures/tables against source outputs; archive package/data versions and checksums without committing data.

**Methodological decisions:** final narrative emphasis; which results answer each question; scope of generalization; artifact retention and reproducibility manifest.

**Files/notebooks:** `README.md`, `docs/`, `report/README.md`, all notebooks, final report/presentation files.

**Expected outputs:** final report, presentation, reproducible repository, complete logs and references.

**Completion criteria:** clean setup succeeds; results reproduce; all claims have evidence; limitations and original contribution are explicit; no fabricated/invented material remains.

**Dependencies:** Phases 1–10.

