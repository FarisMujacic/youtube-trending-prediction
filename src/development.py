"""First-day pipelines and scoring for the two development notebooks."""

from __future__ import annotations

import warnings
from time import perf_counter

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator
from sklearn.exceptions import ConvergenceWarning
from sklearn.pipeline import Pipeline
from threadpoolctl import threadpool_limits

from src.config import (
    DEFAULT_CLASSIFICATION_THRESHOLD, ENGAGEMENT_FEATURES, INTERIM_DATA_DIR,
    METADATA_FEATURES, PRIMARY_METRICS, PROCESSED_DATA_DIR, SECONDARY_METRICS, TARGET_COLUMN,
)
from src.evaluation import binary_classification_metrics
from src.features import add_engagement_features, add_metadata_features, validate_feature_allowlist
from src.models import default_classifiers, make_model_pipeline
from src.preprocessing import make_preprocessor, preprocessing_groups
from src.splitting import assert_valid_splits, load_development_partition

FAMILIES = {
    "logistic_regression": "Logistic Regression",
    "random_forest": "Random Forest",
    "gradient_boosting": "Gradient Boosting",
}
BASELINE = "Majority baseline"
METRICS = list(PRIMARY_METRICS + SECONDARY_METRICS)
COUNTS = ["true_negative", "false_positive", "false_negative", "true_positive"]


def development_rows(partition: str) -> pd.DataFrame:
    """Check the saved split before reading labels for just one development period."""
    definition = pd.read_csv(
        INTERIM_DATA_DIR / "split_definition.csv", parse_dates=["first_trending_date"],
        dtype={"video_id": "string", "split": "string"},
    )
    assert_valid_splits(definition, definition["split"])
    rows = load_development_partition(
        PROCESSED_DATA_DIR / "modeling_dataset.csv", definition, partition
    )
    if not rows["first_trending_date"].eq(pd.to_datetime(rows["trending_date"])).all():
        raise ValueError("Development requires first-observed-day records.")
    if set(rows[TARGET_COLUMN]) != {0, 1}:
        raise ValueError("Expected both classes in development.")
    return add_engagement_features(add_metadata_features(rows)).assign(split=partition)


def check_features(features: dict[str, list[str]]) -> None:
    """Require the same ordered metadata and only additional first-day engagement."""
    a, b = features["A"], features["B"]
    validate_feature_allowlist(a + b)
    extra = b[len(a):]
    if (not a or not set(a) <= set(METADATA_FEATURES) or len(set(b)) != len(b)
            or b[:len(a)] != a or not extra or not set(extra) <= set(ENGAGEMENT_FEATURES)):
        raise ValueError("B must extend A metadata with distinct engagement features.")


def estimator_parameters(family: str, params: dict) -> dict:
    """Express the recorded inverse penalty C in the installed sklearn API."""
    options = params.copy()
    if family == "logistic_regression":
        options["solver"] = "lbfgs"
        if "alpha" in default_classifiers()[family].get_params() and "C" in options:
            options["alpha"] = 1 / options.pop("C")
    return options


def build_pipeline(family: str, columns: list[str], params: dict | None = None) -> Pipeline:
    """Construct a fresh estimator with the shared first-day transformations."""
    if family not in FAMILIES:
        raise ValueError(f"Unknown family {family}")
    model = default_classifiers()[family]
    if family == "random_forest":
        model.set_params(n_jobs=1)
    model.set_params(**estimator_parameters(family, params or {}))
    return make_model_pipeline(make_preprocessor(**preprocessing_groups(columns)), model)


def positive_probability(model: BaseEstimator, x: object) -> np.ndarray:
    """Locate class 1 explicitly, including for constant predictions."""
    scores = model.predict_proba(x)[:, list(model.classes_).index(1)]
    if not np.all((scores >= 0) & (scores <= 1)):
        raise ValueError("Expected finite class probabilities between zero and one.")
    return scores


def validation_scores(
    train: pd.DataFrame, validation: pd.DataFrame, features: dict[str, list[str]],
    parameters: dict[str, dict] | None = None,
) -> tuple[pd.DataFrame, dict[str, np.ndarray]]:
    """Time training and batch prediction separately, then score at the default cutoff."""
    check_features(features)
    if set(train["split"]) != {"train"} or set(validation["split"]) != {"validation"}:
        raise ValueError("Use only training and validation partitions.")
    y, actual = train[TARGET_COLUMN], validation[TARGET_COLUMN]
    scores, rows = {}, {}
    models = {BASELINE: (default_classifiers()["dummy_most_frequent"], [])}
    for family, label in FAMILIES.items():
        for experiment in ("A", "B"):
            name = f"{label} {experiment}"
            columns = features[experiment]
            params = None if parameters is None else parameters[name]
            models[name] = (build_pipeline(family, columns, params), columns)

    with warnings.catch_warnings(), threadpool_limits(limits=1):
        warnings.simplefilter("error", ConvergenceWarning)
        for name, (model, columns) in models.items():
            x = train[columns] if columns else np.zeros((len(y), 1))
            holdout = validation[columns] if columns else np.zeros((len(actual), 1))
            start = perf_counter()
            model.fit(x, y)
            fitted = perf_counter()
            scores[name] = positive_probability(model, holdout)
            predicted = perf_counter()
            metrics, matrix = binary_classification_metrics(actual, scores[name])
            if not np.isfinite(list(metrics.values())).all() or matrix.sum() != len(actual):
                raise ValueError(f"Invalid validation result for {name}")
            record = {
                **metrics, **dict(zip(COUNTS, matrix.ravel())),
                "fit_seconds": fitted - start, "prediction_seconds": predicted - fitted,
                "threshold": DEFAULT_CLASSIFICATION_THRESHOLD,
                "raw_features": len(columns),
                "transformed_features": len(model[0].get_feature_names_out()) if columns else 0,
            }
            if name == BASELINE:
                np.testing.assert_array_equal(scores[name], model.predict(holdout))
            elif name.startswith("Logistic"):
                record["iterations"] = int(model[-1].n_iter_.max())
            rows[name] = record
    return pd.DataFrame.from_dict(rows, orient="index").rename_axis("model"), scores


def paired_differences(results: pd.DataFrame) -> pd.DataFrame:
    """Return signed B minus A differences in original metric units."""
    return pd.DataFrame({
        label: results.loc[f"{label} B", METRICS] - results.loc[f"{label} A", METRICS]
        for label in FAMILIES.values()
    }).T.rename_axis("family")
