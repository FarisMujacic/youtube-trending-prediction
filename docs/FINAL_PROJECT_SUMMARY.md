# Final Project Summary

This project predicts sustained observed Trending presence among already-Trending US videos. Class 1 means at least five distinct observed Trending dates in the complete seven-calendar-day window beginning at the first observed appearance. It does not identify first-ever appearance or initial entry.

The pinned data contain 40,949 observations and 6,351 videos; 5,587 have eligible targets. The chronological design contains 3,354 train, 930 validation, 989 final-test, and 314 purged videos. Six learned configurations compare metadata-only A with metadata plus first-day engagement B.

Every learned model exceeded the majority baseline's 0.500 balanced accuracy. Gradient Boosting B had the highest balanced accuracy (0.6303), Logistic Regression B the highest learned F1 (0.7558) and Average Precision (0.8736, marginally above Random Forest B). Engagement improved AP and ROC-AUC for every family but improved F1 only for logistic regression. Important associations included publication lag and category; B models also emphasized like-to-view ratio. These are associations, not causal effects.
