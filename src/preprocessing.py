"""Leakage-safe preprocessing factories for model pipelines."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from src.features import get_experiment_features

PRELIMINARY_CATEGORICAL_FEATURES = ("category_id", "publication_hour", "publication_weekday")
PRELIMINARY_LOG_FEATURES = ("publication_lag_days", "views", "likes", "dislikes", "comment_count")


def make_preprocessor(
    numeric_features: Sequence[str],
    categorical_features: Sequence[str],
    *,
    log_features: Sequence[str] = (),
) -> ColumnTransformer:
    """Build preprocessing to be fitted only within a training pipeline.

    Numeric values receive median imputation and scaling. Categorical values use
    most-frequent imputation and unknown-safe one-hot encoding. Optional log1p
    columns receive median imputation and scaling around the log transformation.
    """
    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "encoder",
                OneHotEncoder(handle_unknown="ignore", sparse_output=True),
            ),
        ]
    )
    transformers = [
        ("numeric", numeric_pipeline, list(numeric_features)),
        ("categorical", categorical_pipeline, list(categorical_features)),
    ]
    if log_features:
        log_pipeline = Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                ("log1p", FunctionTransformer(np.log1p, feature_names_out="one-to-one")),
                ("scaler", StandardScaler()),
            ]
        )
        transformers.append(("log_numeric", log_pipeline, list(log_features)))
    return ColumnTransformer(
        transformers=transformers,
        remainder="drop",
    )


def make_preliminary_preprocessor(experiment: str) -> ColumnTransformer:
    """Apply identical preprocessing to the metadata shared by A and B."""
    features = get_experiment_features(experiment)
    categorical = [name for name in features if name in PRELIMINARY_CATEGORICAL_FEATURES]
    logs = [name for name in features if name in PRELIMINARY_LOG_FEATURES]
    numeric = [name for name in features if name not in categorical and name not in logs]
    return make_preprocessor(numeric, categorical, log_features=logs)

