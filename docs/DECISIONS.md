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

## Decisions still required from evidence

- Invalid/malformed video-ID rule.
- Conflicting duplicate video-date resolution.
- Partially collected date reliability threshold.
- Exact left-censoring exclusion/sensitivity protocol.
- Final feature transforms and allowlists after training-only analysis.
- Exact date cutoffs, CV folds, tuning spaces, and threshold-selection rule.

