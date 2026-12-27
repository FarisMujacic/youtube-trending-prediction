# References and Literature Notes

Only verified sources belong here. Record complete bibliographic metadata, a stable URL or DOI, access date where appropriate, and a short note explaining relevance. Do not cite a title from memory.

## Dataset and technical documentation

1. EE418 project team. [How Long Will a YouTube Video Stay Trending?](project_pitch.pdf). Approved Fall 2026 project pitch.
2. Kaggle. “Trending YouTube Video Statistics.” <https://www.kaggle.com/datasets/datasnaek/youtube-new>. Dataset source; current terms, version, and access date must be recorded when downloaded.
3. scikit-learn developers. “Pipelines and composite estimators.” <https://scikit-learn.org/stable/modules/compose.html>. Guidance for leakage-safe composite preprocessing and models.
4. scikit-learn developers. “Metrics and scoring: quantifying the quality of predictions.” <https://scikit-learn.org/stable/modules/model_evaluation.html>. Definitions and implementation guidance for classification metrics.
5. scikit-learn developers. “TimeSeriesSplit.” <https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.TimeSeriesSplit.html>. Starting point for time-aware cross-validation design; the project's video-date grouping and purge rules still require custom validation.

## Related work to review

Slide 8 of the pitch identifies two starting points for the literature review. Verify citation details and methods before drawing conclusions from either source.

- [McGlash et al., YouTube Trending Analysis](https://github.com/McGlash/YouTube-Trending-Analysis)
- [Decoding YouTube’s Trends (2024)](https://doi.org/10.1109/OTCON60325.2024.10687676)

Search scholarly databases for verified work on YouTube popularity prediction, Trending dynamics, early engagement signals, temporal validation, and persistence/survival modeling. For each selected paper, document:

- Full citation and DOI/URL
- Data source, geography, and collection period
- Prediction target and horizon
- Unit of analysis and feature timing
- Validation design and leakage risks
- Models and metrics
- Findings relevant to this project's controlled A/B feature comparison
- Differences that prevent direct result comparison

The literature review is pending.

## Model development methods

The [report section's method references](MODEL_DEVELOPMENT_REPORT_SECTION.md#method-references) give the bibliographic entries and links for logistic classification, random forests, gradient boosting, expanding validation and random search. These methodological sources support Notebooks 05–06. The separate YouTube literature review above remains open.

