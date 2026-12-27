# Data Dictionary

This living dictionary distinguishes source fields, audit fields, engineered predictors, and target/split metadata. Populate observed dtypes, missingness, valid ranges, and exceptions only after running the data-understanding notebook.

## Source fields

The 16 expected source fields and parsing rules are documented in `data/README.md`. Do not alter their raw representation in `data/raw/`.

## Target and audit fields

| Field | Type | Definition | Model input? |
|---|---|---|---:|
| `first_trending_date` | Date | Earliest valid Trending date observed for a video in this dataset. | No; used for splitting and time-derived feature construction. |
| `window_end_date` | Date | `first_trending_date + 6 days`. | No; target-derived. |
| `trending_day_count_7d` | Integer | Distinct observed video dates from day 0 through day 6, inclusive. | No; directly defines target. |
| `complete_collection_window` | Boolean | Whether all seven calendar dates are present in the reliable dataset-wide collection calendar. | No. |
| `possibly_left_censored` | Boolean | Video's first observed date is the earliest collection date, so prior history is unknowable. | No. |
| `eligible_for_modeling` | Boolean | Complete window and not conservatively left-censored. | No. |
| `stays_trending_5_of_7` | Nullable integer | 1 when the eligible count is at least 5; 0 otherwise; missing when unreliable. | Target only. |
| `split` | Category | `train`, `validation`, `test`, or `purged`. | No. |

## Experiment A candidate features

| Feature | Definition | Initial preprocessing note |
|---|---|---|
| `category_id` | Source category on the first observed day. | Categorical encoding; validate JSON mapping. |
| `title_length` | Number of characters in title. | Numeric; inspect distribution. |
| `title_word_count` | Regex word-token count in title. | Numeric. |
| `title_uppercase_ratio` | Uppercase alphabetic characters divided by all alphabetic characters; 0 if none. | Numeric in [0, 1]. |
| `title_exclamation_count` | Count of `!` in title. | Numeric count. |
| `title_question_count` | Count of `?` in title. | Numeric count. |
| `description_length` | Character count for an available description. | Preserve missing values for training-median imputation. |
| `tag_count` | Number of nonempty pipe-delimited tags; 0 for missing/empty/`[none]`. | Numeric count. |
| `publication_hour` | UTC hour extracted from `publish_time`. | One-hot for preliminary Logistic Regression. |
| `publication_weekday` | Monday=0 through Sunday=6 in UTC. | One-hot for preliminary Logistic Regression. |
| `publication_is_weekend` | 1 for Saturday or Sunday in UTC, 0 for other valid timestamps, missing for invalid or missing timestamps. | Binary. |
| `publication_lag_days` | First observed Trending date minus the publication date in UTC, in calendar days. | Same-day lag is zero. Missing or negative differences are unavailable. The midnight-hours diagnostic is outside the allowlists. |

## Experiment B additional candidates

All values come from the same first-observed-day row.

| Feature | Definition | Zero/disabled handling |
|---|---|---|
| `views` | Source view count. | Coerce invalid values to missing; investigate log transform. |
| `likes` | Source likes. | Missing when ratings are disabled. |
| `dislikes` | Source dislikes. | Missing when ratings are disabled. |
| `comment_count` | Source comment count. | Missing when comments are disabled. |
| `like_to_view_ratio` | `likes / views`. | Missing if views are zero/missing or ratings disabled. |
| `dislike_to_view_ratio` | `dislikes / views`. | Missing if views are zero/missing or ratings disabled. |
| `comment_to_view_ratio` | `comment_count / views`. | Missing if views are zero/missing or comments disabled. |
| `engagement_rate` | `(likes + dislikes + comment_count) / views`. | Missing unless all components and nonzero views are available. |
| `approval_ratio` | `likes / (likes + dislikes)`. | Missing for zero/missing denominator or disabled ratings. |
| `ratings_disabled` | Source availability flag. | Binary indicator retained to contextualize missing counts. |
| `comments_disabled` | Source availability flag. | Binary indicator retained to contextualize missing counts. |

These are candidates, not a claim that every feature will survive training-only redundancy, validity, and usefulness checks. Any allowlist change must preserve Experiment B as Experiment A plus engagement fields and must be recorded in `docs/DECISIONS.md`.

## Always-excluded predictor fields

Identifiers, URLs, target/count/window fields, split labels, observations after the first day, later engagement values, and any summary computed from the future seven-day outcome are excluded. `channel_title` is not in the initial allowlist because high-cardinality identity effects need explicit justification and may encourage memorization.

## Frozen modeling inputs

The candidate definitions above remain valid for Notebooks 04–05. The [selected allowlists](../configs/selected_features.json) omit `title_word_count` and `publication_is_weekend` from both experiments and `engagement_rate` from B. These fields remain available for audit. Training produced 54 transformed columns from A's 10 fields and 64 from B's 20. Use [DEC-DEV-004](DECISIONS.md) and the [evaluation handoff](MODEL_DEVELOPMENT_HANDOFF.md) for the training comparison, exact preprocessing groups and frozen choices.

