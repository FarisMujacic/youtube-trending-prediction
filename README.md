# How Long Will a YouTube Video Stay Trending?

A collaborative machine learning research project for **EE418 – Introduction to Machine Learning, Fall 2026**. The project asks whether information available on a video's first observed day on the US YouTube Trending list can predict sustained Trending presence.

> **Project status.** Development and tuning are complete for the majority baseline and six learned configurations. The 989-video test period remains held out. Start with the [evaluation handoff](docs/MODEL_DEVELOPMENT_HANDOFF.md) or the [development results](docs/EXPERIMENT_LOG.md).

## Team

- Davud Mahmutović
- Faris Mujačić
- Amar Kosovac
- Ena Ćosović

## Problem definition

This is a supervised binary classification problem restricted to videos that have already appeared on the Trending list. It does **not** attempt to predict whether an arbitrary uploaded video will trend.

**Primary research question:** Can machine learning predict whether a YouTube video will appear on the Trending list for at least five out of seven calendar days, starting from its first observed Trending appearance, and does early engagement improve prediction performance?

The dataset records daily Trending observations, so a row is a video-date observation—not necessarily a unique video. The final modeling table must contain exactly one row for each eligible unique video.

### Research questions and hypotheses

| ID | Question | Testable hypothesis |
|---|---|---|
| RQ1 | Can first-day metadata predict sustained Trending presence better than a majority-class baseline? | At least one metadata-only model outperforms the baseline on positive-class F1 and Average Precision. |
| RQ2 | Does adding first-day engagement improve predictive performance? | Under identical splits and selection procedures, Experiment B improves validation/test performance relative to Experiment A. |
| RQ3 | Which first-day properties are associated with model predictions? | Interpretable importance analyses reveal useful metadata and/or engagement signals, without implying causation. |

The hypotheses may be rejected. The study must report the observed evidence rather than force a favorable conclusion.

## Target variable

Let day 0 be a video's **first observed Trending date** in this historical dataset. Consider day 0 through day 6, inclusive:

- **Class 1:** observed on at least 5 distinct Trending dates in that seven-calendar-day window.
- **Class 0:** observed on fewer than 5 distinct Trending dates in that window.
- The appearances need not be consecutive.
- Duplicate rows for the same video and Trending date count once.
- Appearances outside this window do not affect the target.
- A target requires reliable collection coverage on all seven dates.

Illustrative example:

| Calendar day | 0 | 1 | 2 | 3 | 4 | 5 | 6 |
|---|---:|---:|---:|---:|---:|---:|---:|
| On Trending | Yes | No | Yes | Yes | No | Yes | Yes |

With reliable coverage on all seven days, this video receives class 1. The historical collection may start after a video's first-ever Trending appearance. The starter excludes videos already present on the first collection date because their earlier history is unknown.

## Dataset

The project uses the public Kaggle dataset [Trending YouTube Video Statistics](https://www.kaggle.com/datasets/datasnaek/youtube-new), initially limited to:

- `USvideos.csv`
- `US_category_id.json`

The pinned file has 40,949 daily observations and 16 columns. The source version, byte sizes, and SHA-256 checksums are in the [dataset manifest](data/dataset_manifest.json). Notebook 01 reproduces the schema, missingness, duplicate, and collection coverage audit. See the [data dictionary](docs/DATA_DICTIONARY.md) for field definitions.

Important limitations include historical age, US-only coverage, selection bias from studying only already-trending videos, an undocumented Trending selection mechanism, potentially incomplete collection dates, repeated observations, and left/right censoring. Results may not generalize to current YouTube or other countries.

## Original analytical contribution

The central contribution is a controlled comparison. Both experiments use the same eligible videos, target, chronological splits, preprocessing for shared features, model families, tuning budget, threshold-selection rules, and metrics.

| Experiment | Inputs available on first observed Trending day | Purpose |
|---|---|---|
| **A — Metadata only** | Category, title structure, description/tag counts, publication time, and time-to-first-observed-Trending | Measure predictability without popularity signals. |
| **B — Metadata + early engagement** | All Experiment A fields plus first-day views, interactions, safe ratios, and disabled-state indicators | Estimate the incremental predictive value of early engagement. |

Candidate fields are centralized in `src/config.py`. Their final inclusion, transformations, and justification must be based on training-only evidence and documented in `docs/DECISIONS.md`.

## Machine learning workflow

```mermaid
flowchart LR
    A[Raw US daily observations] --> B[Profile collection and duplicates]
    B --> C[Build complete 7-day targets]
    C --> D[Select first observed row per video]
    D --> E[Chronological split with at least 6-day purge]
    E --> E1[Training-only EDA and feature decisions]
    E1 --> F1[Experiment A: metadata]
    E1 --> F2[Experiment B: metadata + engagement]
    F1 --> G[Baseline + 3 model families]
    F2 --> G
    G --> H[Time-aware tuning on development data]
    H --> I[One final test evaluation]
    I --> J[Interpretation, limitations, report]
```

The complete pipeline covers acquisition, understanding, EDA, cleaning, feature engineering, selection, baseline comparison, three model families, time-aware validation, leakage controls, evaluation, interpretation, limitations, and reproducible reporting.

## Repository structure

```text
youtube-trending-prediction/
├── README.md                 # Main project entry point
├── AGENTS.md                 # Guardrails for coding agents
├── requirements.txt          # Complete student environment
├── pyproject.toml            # Package and pytest configuration
├── data/                     # Acquisition guide plus ignored data stages
│   ├── raw/                  # Immutable source files (ignored)
│   ├── interim/              # Auditable intermediate data (ignored)
│   └── processed/            # Video-level modeling data (ignored)
├── notebooks/                # Eight research notebooks with outputs kept local
├── scripts/                  # Reproducible dataset acquisition
├── src/                      # Reusable paths, target, features, splits, models
├── tests/                    # Synthetic unit tests for high-risk logic
├── results/                  # Ignored figures, metrics, and model artifacts
├── docs/                     # Plans, methods, decisions, and collaboration
└── report/                   # Academic report outline
```

Raw and generated data remain local. `.gitkeep` files preserve empty directory structure.

## Environment setup

Python 3.11 or newer is required. Run commands from the repository root. The editable install lets notebooks import `src` when Jupyter runs them from the `notebooks/` folder.

<details>
<summary><strong>Windows PowerShell</strong></summary>

```powershell
py -3 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -e ".[notebook,test]"
python -m ipykernel install --user --name youtube-trending-prediction --display-name "Python (YouTube Trending)"
python -m pytest
```

If script execution is disabled, use `Set-ExecutionPolicy -Scope Process Bypass` in that PowerShell session, then activate again.

</details>

<details>
<summary><strong>macOS and Linux</strong></summary>

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e ".[notebook,test]"
python -m ipykernel install --user --name youtube-trending-prediction --display-name "Python (YouTube Trending)"
python -m pytest
```

</details>

## Dataset acquisition

Activate the project environment. If it predates the downloader, refresh it with `python -m pip install -e ".[notebook,test]"`. Then run from the repository root:

```bash
python -m scripts.download_data
```

KaggleHub uses the pinned version 115 and caches the archive outside the project. The script verifies and copies only the two US files below. A rerun with matching local files skips the download. See the [acquisition guide](data/README.md#download) for cache and authentication details.

```text
data/raw/USvideos.csv
data/raw/US_category_id.json
```

## Running notebooks

Activate the environment, then launch:

```bash
python -m jupyter lab
```

Select **Python (YouTube Trending)**. Run notebooks 01–03 for the data audit, raw EDA, and modeling base. Notebook 04 reproduces the shared split, training-only EDA, and candidate preprocessing. Run 05 and 06 in order with fresh kernels for the default comparison, feature selection, purged searches and validation cutoffs. See the [handoff](docs/MODEL_DEVELOPMENT_HANDOFF.md) for versions and reproduction commands.

Notebook 06 writes local results to `results/metrics/` and plots to `results/figures/development/`. The small [frozen configuration](configs/frozen_model_configurations.json) and [selected columns](configs/selected_features.json) are reviewable copies. Rerunning development leaves these copies unchanged. Notebook 07 can use them directly after 01–04. Notebooks 07–08 remain separate team tasks.

## Sequential implementation roadmap

The phases follow technical dependencies. The [detailed project plan](docs/PROJECT_PLAN.md) gives each phase’s inputs, decisions, outputs, and completion checks.

1. **Setup and acquisition.** Create the Python environment, run the synthetic tests, obtain the two US files, and record their source and checksums. [Acquisition guide](data/README.md)
2. **Data understanding.** Verify shape and schema. Count unique videos, inspect missing values and duplicate video-date pairs, and audit daily collection coverage. [Notebook 01](notebooks/01_data_understanding.ipynb)
3. **Exploratory data analysis.** Describe raw categories, engagement distributions, and data quality. After Phases 4 and 6, return to examine persistence, target balance, and relationships using training rows. Explain what each figure shows and why it matters. [Notebook 02](notebooks/02_exploratory_data_analysis.ipynb)
4. **Cleaning and target construction.** Parse dates and timestamps, apply the documented ID and duplicate rules, and use the audited calendar to check coverage and censoring. Count distinct Trending dates on days 0–6 and keep one first-day row per eligible video. [Notebook 03](notebooks/03_data_preprocessing.ipynb)
5. **Feature engineering and preprocessing.** Derive the first-day candidates after Phase 4. Once Phase 6 freezes the splits, use training rows to decide which candidates to keep and how to handle missingness, encoding, scaling, skew, and redundancy. Place learned steps inside the pipeline. [Notebook 04](notebooks/04_feature_engineering.ipynb)
6. **Validation strategy.** Use the Phase 4 video table to freeze and save chronological train, validation, and test assignments. Keep date cohorts together, verify the six-day minimum purge, and define time-aware development folds. Complete the training-only parts of Phases 3 and 5 before fitting models. [Split protocol](docs/METHODOLOGY.md#chronological-validation)
7. **Model development.** Fit the majority-class baseline and each of the three default model families under both feature sets. Compare the six combinations on development data. [Notebook 05](notebooks/05_model_development.ipynb)
8. **Hyperparameter tuning.** Use the same modest search budget and purged time-aware folds for A and B. Log the search and freeze a configuration and threshold for each model-feature combination using development data. [Notebook 06](notebooks/06_hyperparameter_tuning.ipynb)
9. **Final evaluation.** Evaluate the frozen baseline and all six combinations on the reserved test period. Report the full metric set, PR curves, confusion matrices, and B-minus-A differences within each model family. [Notebook 07](notebooks/07_model_evaluation.ipynb)
10. **Interpretation.** Use coefficients or permutation importance where appropriate, examine both error types, and discuss correlated features and the strength of the evidence for early engagement. [Notebook 08](notebooks/08_model_interpretation.ipynb)
11. **Reporting and reproducibility.** Verify the results from a clean environment. Present the findings, limitations, related work, and future work in the report and presentation. [Report outline](report/README.md)

## Models and justification

| Model | Role and justification |
|---|---|
| Most-frequent `DummyClassifier` | Establishes the minimum comparison and reveals when accuracy is misleading under imbalance. A class-prior probability baseline may also be reported. |
| Logistic Regression | Transparent linear reference; coefficients support interpretation and regularization handles correlated signals when preprocessing is controlled. |
| Random Forest | Captures nonlinearities and interactions, is robust to varied feature scales, and provides a useful tree-ensemble contrast. |
| Gradient Boosting | Builds sequential nonlinear corrections and often performs strongly on structured tabular data with moderate sample size. |

All three learned families run under both experiments, creating six primary model-feature combinations plus baseline(s). Start with reasonable defaults, then apply compact, justified tuning.

## Validation and evaluation

- Split chronologically on `first_trending_date`, keeping an entire date in one partition.
- Use whole-date cutoffs nearest to 60% and 80% of cumulative video counts before purging. Check partition sizes and development class coverage when freezing the splits. Check test class coverage during final evaluation.
- Purge at least six calendar days between adjacent partitions so a preceding video's target window cannot enter the next period.
- Each video belongs to one partition only; the split definition is saved and reused for A and B.
- Use expanding-window or otherwise time-aware cross-validation for tuning.
- Keep the final test partition untouched until features, hyperparameters, and decision thresholds are frozen.
- Prioritize positive-class **F1** and **Average Precision**, subject to the observed class distribution. Report the pitch's **trapezoidal PR-AUC** alongside Average Precision, plus accuracy, precision, recall, ROC-AUC, PR curves, and confusion matrices.

### Non-negotiable leakage controls

1. Use only the selected first-observed-day row for predictors.
2. Never use later views, likes, dislikes, comments, repeated-day counts, last Trending date, window end, or any target-derived summary as input.
3. Fit imputers, scalers, encoders, feature selectors, and data-driven transforms on training data only inside pipelines.
4. Perform target-informed EDA on training data—not final test data.
5. Apply resampling or class weighting only within training folds if later justified.
6. Reuse identical rows, splits, folds, metrics, and search effort across A and B.

## Collaboration and Git workflow

Read [docs/CONTRIBUTING.md](docs/CONTRIBUTING.md) before contributing. In brief:

1. Pull the current `main` and create a focused branch such as `feature/target-construction` or `docs/project-report`.
2. Keep reusable logic in `src/`, synthetic safeguards in `tests/`, and experimental notes in `docs/EXPERIMENT_LOG.md`.
3. Coordinate before changing shared interfaces or the same notebook; clear notebook outputs before review.
4. Open a GitHub Issue for a scoped task and a pull request that states purpose, validation, methodological effects, and documentation changes.
5. Require review, keep `main` stable, and never commit raw data, credentials, environments, or large generated models.

No task or branch is assigned to a specific person; the team decides distribution collaboratively.

## Progress checklist

- [x] Repository structure and environment definitions
- [x] Central paths, constants, feature allowlists, and evaluation conventions
- [x] Starter loading, target, feature, preprocessing, split, model, and evaluation utilities
- [x] Synthetic tests for target edge cases, safe ratios, leakage allowlists, and temporal splits
- [x] Structured notebook and report templates
- [x] Approved pitch added and cross-checked
- [x] Pinned US files downloaded and provenance/checksums recorded
- [x] Raw schema, IDs, duplicates, and collection-calendar audit completed
- [x] Raw EDA completed with figures and source anomalies audited
- [x] Primary duplicate, identifier, coverage, and censoring rules documented
- [x] Preliminary video-level modeling dataset generated and validated
- [x] Shared chronological split and purge dates frozen
- [x] Candidate features audited on training rows and preliminary pipelines fitted
- [x] Majority baseline and Logistic Regression A/B evaluated on validation
- [x] Final feature allowlists, purged development folds, and remaining model families
- [x] Hyperparameters and thresholds selected without test data
- [x] Frozen configurations evaluated on the final test and comparison tables and plots generated
- [x] Interpretation, limitations, reproducibility documentation, and academic report completed
- [ ] Presentation intentionally deferred outside the current authorized scope

## Final findings

On the 989-video chronological final test, all learned models exceeded the all-positive majority baseline's 0.500 balanced accuracy. Gradient Boosting B achieved the best balanced accuracy (0.6303); Logistic Regression B achieved the best learned F1 (0.7558) and Average Precision (0.8736). Adding first-day engagement improved Average Precision, ROC-AUC, and balanced accuracy for every family, but improved thresholded F1 only for logistic regression. Publication lag and category were important metadata associations, while like-to-view ratio was prominent in Experiment B. These are historical predictive associations, not causal effects.

Reproduce aggregate final artifacts with `python -m scripts.run_final_evaluation` only after reviewing the frozen protocol; do not use repeated final-test runs for development. See [reproducibility](docs/REPRODUCIBILITY.md), the [final summary](docs/FINAL_PROJECT_SUMMARY.md), and the [report](report/Final_ML_Project_Report.pdf).

## Expected deliverables

- Reproducible data preparation and one-row-per-video modeling table
- Documented EDA with explained figures
- Baseline plus Logistic Regression, Random Forest, and Gradient Boosting under both feature experiments
- Time-aware validation, logged tuning, and final metric/curve/confusion-matrix comparisons
- Interpretation and error analysis without causal overclaiming
- Completed experiment and decision logs
- Academic report and presentation following `report/README.md`
- Clean source code, tests, and run instructions

## Known limitations and open decisions

- The first-ever Trending date is unknown for videos present at the start of collection.
- Missing collection dates make some seven-day targets unknowable rather than negative.
- The primary coverage rule flags a clear shortfall. Sensitivity to other coverage and censoring rules remains open.
- Engagement values may reflect disabled ratings/comments; they are treated as unavailable, with indicators retained.
- The source is historical, country-specific, observational, and conditioned on already Trending videos.
- Predictive feature importance is not a causal effect.
- Approximate partition fractions may shift after date-based purging and eligibility exclusions.

## References

- [Approved EE418 project pitch](docs/project_pitch.pdf)
- [Trending YouTube Video Statistics — Kaggle dataset](https://www.kaggle.com/datasets/datasnaek/youtube-new)
- [scikit-learn: Pipelines and composite estimators](https://scikit-learn.org/stable/modules/compose.html)
- [scikit-learn: Model evaluation](https://scikit-learn.org/stable/modules/model_evaluation.html)
- [scikit-learn: TimeSeriesSplit](https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.TimeSeriesSplit.html)

Project-specific literature must be reviewed and added to [docs/REFERENCES.md](docs/REFERENCES.md); citations must never be invented.
