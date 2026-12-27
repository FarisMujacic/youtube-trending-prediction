# EE418 Progress Consultation — Preliminary Chronological Validation

## Dataset and retention

Kaggle version 115 provides 40,949 daily observations, 6,351 distinct videos, and 16 original fields. After removing 50 duplicate rows and auditing observation windows, the modeling base contains **5,587 videos × 20 columns**. There were no invalid IDs or Trending dates. Class 0 has 1,928 videos (34.51%) and class 1 has 3,659 (65.49%). Of 764 excluded videos, 360 touched a missing date, 128 touched the suspected partial date, 200 were potentially left-censored, and 76 were right-censored. These groups were disjoint in this release.

The eight missing dates were January 10–11 and April 8–13, 2018. On May 15, 199 raw rows represented just 149 distinct videos, below the coverage threshold of 190. Both conflicting pairs occurred that day. Retaining the first source record per video-date and excluding windows crossing the partial date kept the first-day conflict out of model inputs. Raw EDA found that Entertainment led at both observation grains, engagement was strongly right-skewed, and the median video had six observed appearances. [Coverage figure](../results/figures/eda/collection_coverage.png) · [Retention figure](../results/figures/preprocessing/video_retention.png) · [Data decisions](DECISIONS.md)

## Shared chronological split

Cutoffs use IDs and first observed dates, with whole date cohorts closest to 60% and 80% of cumulative video counts before purging. Both experiments reuse the same assignments. There are **314 purged videos**, leaving 5,273 assigned to active partitions.

| Partition | First observed Trending dates | Videos | Latest target-window end | Class 0 / Class 1 |
|---|---|---:|---|---|
| Train | 2017-11-15 to 2018-02-09 | 3,354 | 2018-02-15 | 1,400 / 1,954 |
| Purge 1 | 2018-02-10 to 2018-02-15 | 190 | — | — |
| Validation | 2018-02-16 to 2018-03-22 | 930 | 2018-03-28 | 247 / 683 |
| Purge 2 | 2018-03-23 to 2018-03-28 | 124 | — | — |
| Final test | 2018-03-29 to 2018-06-08 | 989 | 2018-06-14 | Held out |

The active split is 63.6% train, 17.6% validation, and 18.8% test. Each earlier outcome window ends before the next partition starts. [Split assignments](../data/interim/split_definition.csv) · [Timeline](../results/figures/development/chronological_split.png)

## Features and training-only findings

- **A, 12 candidates.** First-day category, title length and word count, uppercase ratio, exclamation and question marks, description length, tag count, UTC hour and weekday, weekend indicator, and publication lag. Lag is a difference between UTC calendar dates. The source gives no Trending time of day, so same-day publication receives lag zero and exact elapsed hours are unavailable.
- **B, 23 candidates.** All of A plus first-day views, likes, dislikes and comments, their three ratios to views, engagement rate, approval ratio, and two disabled-state flags. Disabled measurements and ratios with missing or zero denominators are treated as missing.
- **Training evidence.** Class 1 made up 58.26% of training rows. The positive rate was 75.4% in Music (414 videos), 54.5% in Entertainment (838), and 42.5% in Sports (214). Positive videos had a median first-day view count of 202,386 versus 98,392 for negatives, and a median publication lag of one versus two days. The median title word count was eight in both classes. Like-to-view ratio and engagement rate had a Spearman correlation of 0.970, and title length and title word count had a correlation of 0.924. There were 63 missing description lengths and 62 missing engagement-rate values.
- **Preprocessing.** Training-only median numeric imputation, modal categorical imputation, unknown-safe one-hot encoding of category, hour and weekday, log1p for the count and lag fields, and numeric scaling. The same metadata transformations were verified for A and B. All features remain preliminary candidates. Identifiers, outcomes, window calculations, and later snapshots are outside the allowlists.

[Training category rates](../results/figures/development/training_target_and_categories.png) · [Class-wise engagement](../results/figures/development/training_engagement_by_class.png) · [Lag](../results/figures/development/training_publication_lag.png) · [Correlations](../results/figures/development/training_feature_correlations.png)

## Preliminary validation at threshold 0.5

| Model | Accuracy | Precision | Recall | F1 | Average Precision | Trapezoidal PR-AUC | ROC-AUC | Balanced accuracy | Specificity |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Majority baseline | 0.7344 | 0.7344 | 1.0000 | 0.8469 | 0.7344 | 0.8672 | 0.5000 | 0.5000 | 0.0000 |
| Logistic Regression A | 0.6839 | 0.7988 | 0.7613 | 0.7796 | 0.8465 | 0.8461 | 0.6829 | 0.6155 | 0.4696 |
| Logistic Regression B | 0.7097 | 0.8041 | 0.7994 | 0.8018 | 0.8566 | 0.8563 | 0.7028 | 0.6305 | 0.4615 |

| Model | True negatives | False positives | False negatives | True positives |
|---|---:|---:|---:|---:|
| Majority baseline | 0 | 247 | 0 | 683 |
| Logistic Regression A | 116 | 131 | 163 | 520 |
| Logistic Regression B | 114 | 133 | 137 | 546 |

Compared with A, engagement increased Average Precision by 0.0101, ROC-AUC by 0.0199, and balanced accuracy by 0.0150. At 0.5 it recovered 26 more positives and misclassified two additional negatives. The majority baseline predicts all positives and has the highest positive F1. Its zero specificity, chance-level ROC-AUC, and 0.5000 balanced accuracy make the trade-off apparent. The trapezoidal endpoint interpolation gives the constant-score baseline a high PR-AUC. Its Average Precision equals the validation positive rate, 73.44%.

These results describe one historical US validation period with a higher positive rate than training. They provide preliminary evidence for first-day engagement under Logistic Regression. Final generalization remains unevaluated. [Metrics CSV](../results/metrics/preliminary_validation_metrics.csv) · [Confusion matrices](../results/figures/development/validation_confusion_matrices.png) · [Precision–recall curves](../results/figures/development/validation_precision_recall.png)

## Questions and next steps

1. Should the report show sensitivity to stricter collection coverage or stronger censoring assumptions after gaps?
2. Should the later feature comparison keep both weekday and weekend and both highly correlated engagement ratios? Can the team quantify performance trade-offs with purged training folds?
3. Should preliminary ranking and balanced accuracy guide the later threshold protocol given the train-to-validation change in class prevalence?

The remaining phases are the Random Forest and Gradient Boosting comparisons, purged development tuning, final evaluation, interpretation, and the report. The saved test partition remains held out.

## Development update • 2026-12-27

The consultation above records the preliminary stage. Notebooks 05 and 06 now complete development. The original modeling table and chronological split reproduced byte for byte. All 38 original tests and 28 additional checks passed. Both development notebooks ran twice from clean kernels with identical search scores and selected settings.

- Training CV supported removing title word count, weekend and aggregate engagement rate as a group. The selected pair has 10 and 20 raw inputs (54 and 64 transformed).
- Four expanding folds compared 72 configurations with identical A/B budgets. Random Forest A retained its default. Gradient Boosting B led mean fold AP at 0.8496.
- On validation, Random Forest B led AP (0.8748) and Gradient Boosting B led balanced accuracy (0.6829). With engagement, AP increased in all families. F1 changed by +0.0064, −0.0400 and −0.0532 for Logistic Regression, Random Forest and Gradient Boosting. The majority baseline still led positive F1 at 0.8469 with zero specificity.
- Validation informed the cutoffs. These results do not measure final generalization. The coverage sensitivity question remains open.

Next, follow the [handoff](MODEL_DEVELOPMENT_HANDOFF.md) for one evaluation of the frozen pipelines in Notebook 07. Notebook 08 covers interpretation and errors. The [experiment log](EXPERIMENT_LOG.md), [report section](MODEL_DEVELOPMENT_REPORT_SECTION.md) and [presentation notes](MODEL_DEVELOPMENT_PRESENTATION_NOTES.md) support the team write-up.
