"""Interpretable baseline and model factories."""

from __future__ import annotations

from sklearn.base import BaseEstimator
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from src.config import RANDOM_SEED


def make_logistic_regression(random_seed: int = RANDOM_SEED) -> LogisticRegression:
    """Return the project's untuned Logistic Regression configuration."""
    return LogisticRegression(max_iter=1_000, random_state=random_seed)


def default_classifiers(random_seed: int = RANDOM_SEED) -> dict[str, BaseEstimator]:
    """Return untuned estimators for the baseline and required model families."""
    return {
        "dummy_most_frequent": DummyClassifier(strategy="most_frequent"),
        "logistic_regression": make_logistic_regression(random_seed),
        "random_forest": RandomForestClassifier(
            n_estimators=300,
            random_state=random_seed,
            n_jobs=-1,
        ),
        "gradient_boosting": GradientBoostingClassifier(random_state=random_seed),
    }


def make_model_pipeline(
    preprocessor: ColumnTransformer, estimator: BaseEstimator
) -> Pipeline:
    """Bind preprocessing and estimation so transforms fit on training data only."""
    return Pipeline(steps=[("preprocess", preprocessor), ("model", estimator)])

