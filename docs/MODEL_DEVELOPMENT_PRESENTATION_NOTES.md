# Model development • two slides in about 85 seconds

## Slide 1 • How we simulated a later prediction

Use the [training timeline](../results/figures/development/cross_validation_timeline.png) from Notebook 06. Point to one six-day gap. Keep three short lines beside it.

- Same videos and four chronological folds for A and B
- 10 metadata inputs plus 10 first-day engagement inputs in B
- Three model families and a training-majority baseline

## Slide 2 • Engagement improved ranking, with a recall trade-off

Use the [selected validation comparison](../results/figures/development/tuned_validation_comparison.png) or the compact table below. Label the slide **Validation, 930 videos**. AP means Average Precision.

| Family | AP A → B | F1 A → B |
|---|---:|---:|
| Logistic Regression | 0.8456 → 0.8570 | 0.7482 → 0.7546 |
| Random Forest | 0.8499 → 0.8748 | 0.7193 → 0.6793 |
| Gradient Boosting | 0.8438 → 0.8683 | 0.7241 → 0.6709 |

## Speaking script

**Slide 1, about 42 seconds**

We wanted to know whether early engagement helps us predict which videos stay Trending. I compared ten metadata features with the same ten plus first-day engagement. Logistic Regression combines weighted signals, Random Forest averages many trees, and Gradient Boosting builds trees that correct earlier mistakes. Our baseline simply predicts the most common class.

To simulate future predictions, I trained on earlier dates and checked four later periods. Each outcome takes seven days to observe. Leaving six days between periods stops a training label from using information from the next period. Each model also learned its preprocessing from its own training rows.

**Slide 2, about 43 seconds**

I selected settings by Average Precision, which measures how well persistent videos rank near the top. On validation, engagement improved that ranking for all three models. Random Forest rose from about 0.85 to 0.875.

Choosing a cutoff is a separate decision. I gave equal weight to recognizing both classes. Gradient Boosting with engagement reached 68 percent balanced accuracy, but missed almost half the positives. Both tree models lost F1 with engagement.

The majority baseline had the highest F1 because most videos were positive, yet it missed every negative. These are validation results. The later test period is still reserved.

## Numbers to remember

- 3,354 training, 930 validation, 314 purged, 989 reserved. Seed 42.
- 58.26% training positives and 73.44% validation positives. Baseline F1 0.8469 and specificity zero.
- Four folds, 72 configurations, 288 tuning fits, plus 48 feature-comparison fits.
- Highest training CV AP 0.8496 for Gradient Boosting B. Highest validation AP 0.8748 for Random Forest B. Highest validation balanced accuracy 0.6829 for Gradient Boosting B.

## Likely questions

1. **What counts as persistent?** At least five distinct dates in days 0–6 starting on the first observed Trending date. Dates need not be consecutive.
2. **Why say first observed?** The collection can miss earlier history. We cannot recover a video's first-ever Trending appearance.
3. **Why exclude missing dates?** Collection gaps make absence uncertain. The primary rule requires reliable coverage on all seven dates.
4. **Why avoid random splitting?** It can train on future patterns and mix nearby date cohorts. The intended use is prediction for later videos.
5. **Why six days?** A Monday outcome uses dates through Sunday. If validation starts the following Monday, training can start its last outcome on the previous Monday. Tuesday through Sunday are purged.
6. **Why group dates?** All videos from one first-day cohort face the same historical conditions. Keeping them together also protects the time boundary.
7. **Why refit preprocessing?** Medians, scales and known category levels can reveal the future input distribution. Each fold must estimate them using only its earlier rows.
8. **How were features removed?** We compared full and simpler lists within training. Weekend repeats weekday information, word count overlaps length, and aggregate rate combines component rates. Both mean AP losses had to stay within 0.002.
9. **What happens if comments are disabled?** The count and affected ratios become missing. We retain a flag and learn the fill value on the training fold.
10. **Why use Logistic Regression?** It estimates linear log odds. L2 discourages extreme weights but complex interactions need extra terms.
11. **How do the tree models differ?** Forests average independently randomized trees. Boosting fits new trees to reduce the current loss, so each stage depends on earlier stages.
12. **What is overfitting?** A model can learn details peculiar to earlier examples that fail to repeat. Shallower trees, larger leaves and regularization can limit it.
13. **What is tuning?** We compare settings chosen before fitting, such as depth or penalty strength, on later training folds. We keep the best mean AP and include the defaults.
14. **Why random search for ensembles?** The full product is expensive. Twelve sampled alternatives per family limit cost. A and B receive identical draws.
15. **Did tuning always win?** No. Random Forest A kept the default on the reduced inputs. Selecting by CV also cannot guarantee higher later scores.
16. **Why can a constant prediction score well?** With 683 positives among 930 videos, always predicting positive gives recall 1 and precision 0.7344. Their harmonic mean is 0.8469. All 247 negatives are misclassified.
17. **How does ROC-AUC differ from accuracy?** ROC-AUC measures the chance of ranking a random positive above a negative, counting half credit for ties. Accuracy counts correct classifications at a chosen cutoff.
18. **Why distinguish AP and PR-AUC?** AP weights precision by recall increases. Trapezoidal integration connects points linearly, giving the constant baseline 0.8672 versus AP 0.7344.
19. **Why select thresholds by balanced accuracy?** It averages sensitivity and specificity, so the abundant positives cannot dominate. Ties go nearest to 0.50, then lower.
20. **Why did F1 fall for both ensembles?** The chosen B cutoffs rejected more negatives but also missed more positives. F1 omits true negatives, so it gives no direct credit for those correct rejections.
21. **Is validation an unbiased final estimate?** No. We selected cutoffs on that block. Notebook 07 evaluates all frozen choices once on the reserved period.
22. **Does engagement cause persistence?** The data show predictive associations among already-Trending US videos in 2017–18. Other factors could explain them.
