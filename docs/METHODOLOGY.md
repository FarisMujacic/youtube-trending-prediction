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

Exact duplicates and conflicting duplicate video-date records must be profiled separately. The current starter uses first-row retention only as deterministic scaffold behavior; the production rule must examine which fields conflict and be recorded before generating the modeling dataset.

Dataset-wide date presence alone may miss partially collected days. Phase 2 audits daily row counts, unique-video counts, and category coverage to justify a reliability rule. Pass the audited reliable dates to `build_video_targets`. Keep observed records from unreliable days when finding the first appearance, and withhold labels for any windows touching one of those days. The helper's default calendar checks date presence only and is provisional.

## Feature experiments

- **A:** only first-day metadata candidates in `METADATA_FEATURES`.
- **B:** exactly the same metadata plus first-day engagement candidates in `ENGAGEMENT_FEATURES`.

Both experiments use the same eligible rows, target, partitions, folds, model families, tuning effort, threshold rule, and metrics. When ratings or comments are disabled, their affected counts are missing. Zero or missing denominators produce missing ratios. Select predictors with the configured allowlist for each experiment. Fit data-driven transformations, imputers, encoders, and scalers on the training rows of each fold inside the pipeline.

## Chronological validation

Partition by `first_trending_date`, never random row mixing. The initial proposal is approximately 60% train, 20% validation, and 20% test by ordered unique dates. Keep every video with the same first date in one partition and save the video/date/split mapping.

An earlier video's target window ends six days after its first date. Require `max(earlier first date) + 6 days < min(later first date)` across adjacent partitions. Exclude purged rows from fitting and evaluation. Check realized sizes and development class counts when freezing splits. Inspect test class counts during final evaluation.

Start with expanding folds inside training, grouped by date and purged by calendar time. Use the later validation block to compare configurations and select thresholds before opening the test set. If training dates or class counts cannot support valid folds, use a smaller search on a purged chronological development split and document the limitation.

## Models

The most-frequent `DummyClassifier` is the required baseline; a class-prior probability baseline is optional. Required learned families are Logistic Regression, Random Forest, and Gradient Boosting. Each is fit with A and B. Defaults precede compact tuning. Searches must be comparable across experiments and computationally reasonable for a university project.

Candidate search dimensions may include regularization strength/class weight for logistic regression; tree count, depth, leaf size, and feature sampling for random forest; and learning rate, estimator count, depth/leaf constraints, and subsampling for gradient boosting. Exact spaces are finalized after training data inspection and logged before results are selected.

## Thresholds and metrics

Freeze a configuration and threshold for each of the six model-feature combinations using development data. Record the final fit procedure before opening the test set and apply it consistently to A and B. Keep the most-frequent baseline's hard prediction fixed.

Positive-class F1 and Average Precision are primary, contingent on observed class balance. The pitch also calls for PR-AUC. Report trapezoidal PR-AUC separately from Average Precision, which weights precision by changes in recall. Include accuracy, precision, recall, ROC-AUC, precision-recall curves, and confusion matrices. [Average Precision definition](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.average_precision_score.html) · [Trapezoidal AUC definition](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.auc.html)

Evaluate the frozen baseline and all six combinations on the same test period. Report B-minus-A differences within each family, development fold variability where feasible, class imbalance, and false positives and negatives. Use this evaluation to answer the research questions and report the outcome. Keep development decisions fixed.

## Interpretation

Use logistic coefficients after accounting for preprocessing, permutation importance on held-out data where appropriate, and structured misclassification analysis. Tree impurity importance may be supplementary but should not stand alone. Discuss correlated features and stability. Predictive importance does not establish that changing a feature would change Trending persistence.

## Reproducibility

Centralize paths/constants, use `RANDOM_SEED = 42` where algorithms are stochastic, log package versions and dataset checksums, save split definitions, use pipelines, keep notebooks ordered/output-conscious, and record every formal run. Reproduce final results from a clean environment before reporting.

