# Methodology Protocol

This pre-analysis protocol follows the [approved EE418 pitch](project_pitch.pdf). The decisions and experiment logs track protocol changes and executed runs.

## Study population and estimand

The study population is eligible videos observed at least once on the historical US YouTube Trending list. The predictive question concerns sustained observed Trending presence, conditional on already reaching the list. It does not estimate a causal effect or predict initial entry into Trending.

## Unit of analysis and target

The source unit is a video-date observation. The modeling unit is a unique video. For each video:

1. Parse `trending_date` with `%y.%d.%m` and deduplicate video-date pairs under a documented rule.
2. Identify the first observed Trending date.
3. Form a seven-calendar-day window from day 0 through day 6.
4. Require reliable dataset-wide collection coverage for every date in that window.
5. Count distinct appearances only inside the window.
6. Set `stays_trending_5_of_7 = 1` for five or more distinct appearances and `0` for fewer than five.
7. Exclude unreliable windows and conservatively flag/exclude the earliest collection cohort for left censoring.
8. Retain one source row from the first observed date for predictors.

The actual first-ever Trending appearance is unknowable and must not be claimed.

## Duplicate and collection-calendar protocol

Remove exact copies and keep the first source row for each remaining duplicated video-date key. Keep an audit of differing fields. For version 115, both conflicting pairs occur on an unreliable date and no conflicting first-day record enters the modeling base.

For the primary analysis, a date must be present and have at least 95% of the median distinct valid video count among present dates. This flags May 15, 2018, which has 149 distinct videos in 199 rows. Pass the audited reliable dates to `build_video_targets`. Keep observed records from unreliable dates when finding the first appearance and withhold labels for windows touching any unreliable date. Coverage above the threshold is a working assumption. See the [decision log](DECISIONS.md#decision-dec-data-003--primary-collection-coverage-and-censoring) and the [consultation summary](PROGRESS_UPDATE.md).

## Feature experiments

- **A:** only first-day metadata candidates in `METADATA_FEATURES`.
- **B:** exactly the same metadata plus first-day engagement candidates in `ENGAGEMENT_FEATURES`.

Both experiments use the same eligible rows, target, partitions, folds, model families, tuning effort, threshold rule, and metrics. When ratings or comments are disabled, their affected counts are missing. Zero or missing denominators produce missing ratios. Select predictors with the configured allowlist for each experiment. Fit data-driven transformations, imputers, encoders, and scalers on the training rows of each fold inside the pipeline.

For the preliminary run, use UTC calendar dates for publication lag. The Trending snapshot time is unavailable. Use training median imputation and scaling for numeric features, modal imputation and one-hot encoding for category, hour and weekday, and log1p for lag and the four engagement counts before numeric scaling. Notebook 04 documents the training evidence for these choices.

## Chronological validation

Partition by `first_trending_date`. Use whole-date boundaries nearest to 60% and 80% cumulative video counts before purging. The initial date-count approximation sent nearly 75% of the eligible videos to training. Keep each date cohort together and reuse one saved video/date/split mapping for both experiments.

An earlier video's target window ends six days after its first date. Require `max(earlier first date) + 6 days < min(later first date)` across adjacent partitions. Exclude purged rows from fitting and evaluation. Check realized sizes and development class counts when freezing splits. Inspect test class counts during final evaluation.

Start with expanding folds inside training, grouped by date and purged by calendar time. Use the later validation block to compare configurations and select thresholds before opening the test set. If training dates or class counts cannot support valid folds, use a smaller search on a purged chronological development split and document the limitation.

## Models

The most-frequent `DummyClassifier` is the required baseline; a class-prior probability baseline is optional. Required learned families are Logistic Regression, Random Forest, and Gradient Boosting. Each is fit with A and B. Defaults precede compact tuning. Searches must be comparable across experiments and computationally reasonable for a university project.

Candidate search dimensions may include regularization strength/class weight for logistic regression; tree count, depth, leaf size, and feature sampling for random forest; and learning rate, estimator count, depth/leaf constraints, and subsampling for gradient boosting. Exact spaces are finalized after training data inspection and logged before results are selected.

## Thresholds and metrics

Freeze a configuration and threshold for each of the six model-feature combinations using development data. Record the final fit procedure before opening the test set and apply it consistently to A and B. Keep the most-frequent baseline's hard prediction fixed.

Positive-class F1 and Average Precision are primary, contingent on observed class balance. The pitch also calls for PR-AUC. Report trapezoidal PR-AUC separately from Average Precision, which weights precision by changes in recall. Include accuracy, precision, recall, ROC-AUC, precision-recall curves, and confusion matrices. [Average Precision definition](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.average_precision_score.html) · [Trapezoidal AUC definition](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.auc.html)

The preliminary baseline and Logistic Regression runs use threshold 0.5 and score validation only. Report balanced accuracy and specificity to show how each model treats the negative class when positive-class F1 favors the majority baseline.

Evaluate the frozen baseline and all six combinations on the same test period. Report B-minus-A differences within each family, development fold variability where feasible, class imbalance, and false positives and negatives. Use this evaluation to answer the research questions and report the outcome. Keep development decisions fixed.

## Interpretation

Use logistic coefficients after accounting for preprocessing, permutation importance on held-out data where appropriate, and structured misclassification analysis. Tree impurity importance may be supplementary but should not stand alone. Discuss correlated features and stability. Predictive importance does not establish that changing a feature would change Trending persistence.

## Reproducibility

Centralize paths/constants, use `RANDOM_SEED = 42` where algorithms are stochastic, log package versions and dataset checksums, save split definitions, use pipelines, keep notebooks ordered/output-conscious, and record every formal run. Reproduce final results from a clean environment before reporting.

## Development protocol for Notebooks 05 and 06

The original 12/23 candidates and the frozen split remain the reference. Notebook 05 uses the repository defaults, including 300 forest trees, on those candidates. It measures wall time for pipeline fitting and validation probability prediction separately. The baseline learns the training majority on constant input. Logistic Regression uses L2 regularization and L-BFGS with a 1,000 iteration cap. Every comparison uses seed 42 and single-worker fits.

**Feature comparison.** Compare two fixed designs using all three defaults in training CV. The reduced design omits word count (character length also captures within-word variation), weekend (derivable from weekday) and total engagement rate (sum of three component rates when available). Component rates preserve differences in interaction type and can survive partial disabling. Retain approval share as a separate contrast between positive and negative reactions and retain both disabled flags. Fit no correlation screen on pooled folds. Average fold AP equally across families within each experiment. Prefer the smaller pair if neither A nor B loses more than 0.002 absolute AP, a small practical tolerance of 0.2 percentage points for simplifying the design. This is a design preference, with no claim of statistical equivalence.

**Calendar and selection.** Sort distinct training dates and split them into five consecutive blocks as evenly as possible, allocating remainder dates to earlier blocks. Use blocks 2–5 as four successive validation periods. Train on all earlier cohorts whose day 6 precedes the block. Require both classes on both sides. Fit every transformation inside each training fold. Compare candidates by unweighted mean Average Precision (AP), then mean positive F1 at 0.50, then candidate order with the default first. AP assesses ranking without committing to a threshold. F1 remains a primary reporting metric. Report population standard deviations across folds. Fold reuse for feature and model selection makes these development estimates optimistic.

**Search budget per experiment.** Use scikit-learn ParameterGrid for Logistic Regression and ParameterSampler without replacement for each ensemble. Supply the resulting lists to GridSearchCV. Include the default once. Reuse the same ordered candidates for A and B. Stop on fit errors, convergence warnings or non-finite results.

| Family | Candidate values | Total including default |
|---|---|---:|
| Logistic Regression | C {0.01, 0.1, 1, 10, 100}, weight {none, balanced} | 10 |
| Random Forest | trees {100, 200, 300, 500}, depth {unlimited, 5, 10, 15, 20}, split {2, 5, 10}, leaf {1, 2, 4, 8}, features {sqrt, log2}, weight {none, balanced} | 13 |
| Gradient Boosting | trees {50, 100, 150, 200}, learning rate {0.01, 0.05, 0.1, 0.2}, depth {2, 3, 4}, split {2, 5, 10}, leaf {1, 2, 4}, subsample {0.8, 1.0} | 13 |

C spans light to strong shrinkage. Weights test the effect of unequal class counts. Depth, split and leaf limits constrain tree complexity. Sampling varies tree diversity and boosting rate trades step size against tree count. Twelve alternatives per ensemble limit runtime on a laptop.

**Decision rule.** Fit each winner on training. On validation, scan 0.00 through 1.00 in steps of 0.01, predicting positive for probability at least the cutoff. Maximize balanced accuracy to weight sensitivity and specificity equally despite changing prevalence. Break ties by distance to 0.50 and then lower threshold. Keep the majority prediction fixed. Report both 0.50 and selected results. Threshold selection reuses validation, so its performance can be optimistic. For the single final assessment, recreate all seven fits on training alone to preserve the score scale used for threshold selection. Keep both purges and validation out of fitting.

