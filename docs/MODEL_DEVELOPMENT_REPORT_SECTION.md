# Model development and validation

We asked whether first-day engagement helps identify videos that appear on at least five distinct Trending dates in the seven calendar days starting with their first observed appearance. Earlier appearances may be unknown. We used one record per eligible US video and excluded windows with unreliable collection coverage. We reserved 3,354 videos for training and 930 later videos for validation.

Experiment A began with 12 metadata features. Experiment B added 11 engagement features. Training data showed strong rank correlations between title length and word count (0.924) and between like rate and engagement rate (0.970). We compared both full lists against a simpler pair that omitted word count, the weekend indicator derivable from weekday and the aggregate rate obtainable from component rates. Average Precision (AP) across default families increased by 0.0021 for A and decreased by 0.0005 for B. Both changes met our tolerance of at most 0.002 loss. The selected lists contained 10 and 20 inputs. Disabled interactions remained missing until imputation, with availability flags retained.

The baseline predicted the training majority. Regularized Logistic Regression models log odds as a weighted sum of predictors [1]. Random Forest averages randomized decision trees to capture interactions [2]. Gradient Boosting adds trees sequentially to reduce classification loss [3].

We used four expanding training windows [4]. Videos sharing a first observed date stayed together. Because an outcome uses six additional days, we removed the six calendar days preceding each validation block from its training history. Each pipeline learned imputation, category encoding and scaling within its training fold. Both experiments used identical folds and candidates. We evaluated ten logistic settings and twelve random alternatives [5] plus the default for each ensemble. Mean AP determined selection, with F1 at 0.50 breaking ties. Random Forest A retained its default.

After refitting on training, we chose validation cutoffs that maximized balanced accuracy, giving both classes equal weight. Engagement improved AP for every family. Random Forest B achieved the highest validation AP (0.8748). Gradient Boosting B achieved the highest balanced accuracy (0.6829), detecting 205 of 247 negatives but missing 317 of 683 positives. Both ensembles lost F1 with engagement at their selected cutoffs. The majority rule achieved F1 of 0.8469 while detecting no negatives. These historical associations cannot establish causality. Reusing validation for cutoff selection may inflate performance. Generalization awaits the reserved test period.

## Supporting tables

**Table 1.** Settings selected by training cross-validation and cutoffs selected on validation. Split and leaf are minimum sample counts. Logistic fits used L2, L-BFGS and a 1,000 iteration limit. All stochastic fits used seed 42.

| Model | Selected parameters | Cutoff |
|---|---|---:|
| Logistic Regression A | C 0.1, balanced | 0.47 |
| Logistic Regression B | C 0.1, balanced | 0.49 |
| Random Forest A | 300 trees, unlimited depth, split 2, leaf 1, sqrt, unweighted | 0.60 |
| Random Forest B | 300 trees, depth 20, split 2, leaf 2, sqrt, balanced | 0.62 |
| Gradient Boosting A | 100 trees, rate 0.05, depth 3, split 5, leaf 1, subsample 0.8 | 0.61 |
| Gradient Boosting B | 200 trees, rate 0.01, depth 4, split 2, leaf 4, subsample 0.8 | 0.66 |

**Table 2.** Validation results on the same 930 videos. AP weights precision by recall increments. PR-AUC integrates by trapezoids, which can overstate the constant baseline's ranking quality. Source files are Notebook 06's `best_hyperparameters.json`, `threshold_selection.csv` and `tuned_validation_results.csv`.

| Validation model | Accuracy | Precision | Recall | Specificity | F1 | AP | PR-AUC | ROC-AUC | Balanced accuracy |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Majority | 0.7344 | 0.7344 | 1.0000 | 0.0000 | 0.8469 | 0.7344 | 0.8672 | 0.5000 | 0.5000 |
| Logistic Regression A | 0.6656 | 0.8370 | 0.6764 | 0.6356 | 0.7482 | 0.8456 | 0.8452 | 0.6792 | 0.6560 |
| Logistic Regression B | 0.6720 | 0.8375 | 0.6867 | 0.6316 | 0.7546 | 0.8570 | 0.8566 | 0.7022 | 0.6591 |
| Random Forest A | 0.6409 | 0.8442 | 0.6266 | 0.6802 | 0.7193 | 0.8499 | 0.8503 | 0.6818 | 0.6534 |
| Random Forest B | 0.6183 | 0.8868 | 0.5505 | 0.8057 | 0.6793 | 0.8748 | 0.8745 | 0.7163 | 0.6781 |
| Gradient Boosting A | 0.6419 | 0.8340 | 0.6398 | 0.6478 | 0.7241 | 0.8438 | 0.8435 | 0.6632 | 0.6438 |
| Gradient Boosting B | 0.6140 | 0.8971 | 0.5359 | 0.8300 | 0.6709 | 0.8683 | 0.8681 | 0.6997 | 0.6829 |

## Method references

1. James, G., Witten, D., Hastie, T., Tibshirani, R., & Taylor, J. (2023). [An Introduction to Statistical Learning with Applications in Python](https://doi.org/10.1007/978-3-031-38747-0). Springer, ch. 4.
2. Breiman, L. (2001). [Random forests](https://doi.org/10.1023/A:1010933404324). *Machine Learning*, 45, 5–32.
3. Friedman, J. H. (2001). [Greedy function approximation. A gradient boosting machine](https://doi.org/10.1214/aos/1013203451). *The Annals of Statistics*, 29(5), 1189–1232.
4. Hyndman, R. J., & Athanasopoulos, G. [Forecasting. Principles and Practice](https://otexts.com/fpp3/toolbox.html), 3rd ed., §5.10. OTexts. The six-day exclusion follows from this project's outcome window.
5. Bergstra, J., & Bengio, Y. (2012). [Random search for hyper-parameter optimization](https://www.jmlr.org/papers/v13/bergstra12a.html). *Journal of Machine Learning Research*, 13(10), 281–305.
