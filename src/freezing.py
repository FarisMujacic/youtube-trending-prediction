"""Validation cutoffs and portable, unfitted pipeline configurations."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from sklearn.pipeline import Pipeline

from src.config import (
    DEFAULT_CLASSIFICATION_THRESHOLD, PROJECT_ROOT, RANDOM_SEED, TARGET_COLUMN,
    TEMPORAL_PURGE_DAYS,
)
from src.development import BASELINE, COUNTS, FAMILIES, METRICS, build_pipeline, check_features
from src.evaluation import binary_classification_metrics
from src.preprocessing import preprocessing_groups

CONFIG_PATH = PROJECT_ROOT / "configs" / "frozen_model_configurations.json"


def threshold_curve(y: pd.Series, scores: np.ndarray) -> pd.DataFrame:
    """Maximize balanced accuracy using integer counts to preserve exact ties."""
    y, scores = np.asarray(y), np.asarray(scores, dtype=float)
    if y.ndim != 1 or y.shape != scores.shape or set(y) != {0, 1}:
        raise ValueError("Expected aligned observations with both classes.")
    if not np.all((scores >= 0) & (scores <= 1)):
        raise ValueError("Expected finite probabilities in [0, 1].")
    cents = np.arange(101)
    predicted = scores[:, None] >= cents / 100
    positives, negatives = (y == 1).sum(), (y == 0).sum()
    tp = predicted[y == 1].sum(axis=0)
    tn = (~predicted[y == 0]).sum(axis=0)
    numerator = tp * negatives + tn * positives
    best = np.flatnonzero(numerator == numerator.max())
    chosen = best[np.argmin(abs(best - round(100 * DEFAULT_CLASSIFICATION_THRESHOLD)))]
    return pd.DataFrame({
        "threshold": cents / 100, "balanced_accuracy": numerator / (2 * positives * negatives),
        "selected": cents == chosen,
    })


def select_thresholds(
    validation: pd.DataFrame, scores: dict[str, np.ndarray], defaults: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Compare validation cutoffs for learned models and retain the fixed baseline."""
    if set(validation["split"]) != {"validation"}:
        raise ValueError("Thresholds require validation rows only.")
    y = validation[TARGET_COLUMN]
    final = defaults.copy()
    curves, choices = [], []
    for name, probabilities in scores.items():
        if name == BASELINE:
            continue
        curve = threshold_curve(y, probabilities)
        curves.append(curve.assign(model=name))
        cutoff = float(curve.loc[curve.selected, "threshold"].item())
        metrics, matrix = binary_classification_metrics(y, probabilities, threshold=cutoff)
        final.loc[name, METRICS] = [metrics[key] for key in METRICS]
        final.loc[name, COUNTS] = matrix.ravel()
        final.loc[name, "threshold"] = cutoff
        reason = ("0.50 maximizes balanced accuracy" if cutoff == DEFAULT_CLASSIFICATION_THRESHOLD
                  else "Higher balanced accuracy than 0.50")
        choices.append({
            "model": name, "reason": reason,
            **{f"default_{k}": defaults.loc[name, k] for k in ["threshold", *METRICS]},
            "selected_threshold": cutoff, **metrics,
        })
    return pd.DataFrame(choices), pd.concat(curves, ignore_index=True), final


def write_json(path: Path, values: dict) -> None:
    path.write_text(json.dumps(values, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def freeze(
    features: dict[str, list[str]], params: dict[str, dict], best: pd.DataFrame,
    results: pd.DataFrame,
) -> dict:
    """Capture decisions and scores without fitting or serializing any estimator."""
    check_features(features)
    models = {}
    for family, label in FAMILIES.items():
        for exp in ("A", "B"):
            name = f"{label} {exp}"
            models[name] = {
                "family": family, "experiment": exp, "parameters": params[name],
                "threshold": float(results.loc[name, "threshold"]),
                "cv_mean_ap": float(best.loc[name, "mean_average_precision"]),
                "cv_std_ap": float(best.loc[name, "std_average_precision"]),
                "validation": results.loc[name, METRICS].to_dict(),
            }
    return {
        "seed": RANDOM_SEED, "sklearn": sklearn.__version__, "target": TARGET_COLUMN,
        "split": "data/interim/split_definition.csv", "purge_days": TEMPORAL_PURGE_DAYS,
        "fit_partition": "train", "threshold_partition": "validation",
        "selection": "4 expanding folds, mean AP then F1 at 0.50 then candidate order",
        "threshold_rule": "Max balanced accuracy, grid 0 to 1 by .01, nearest .50 then lower",
        "baseline": {"strategy": "most_frequent", "validation": results.loc[BASELINE, METRICS].to_dict()},
        "features": features,
        "preprocessing": {e: preprocessing_groups(names) for e, names in features.items()},
        "transforms": "Median, optional log1p, standard scaling. Mode, one-hot, ignore unknown.",
        "transformed_counts": {
            e: int(results.loc[f"Logistic Regression {e}", "transformed_features"])
            for e in features
        },
        "models": models,
    }


def load_frozen(path: Path = CONFIG_PATH) -> dict:
    """Reject inconsistent features, model names, partitions or thresholds."""
    config = json.loads(path.read_text(encoding="utf-8"))
    features = config["features"]
    check_features(features)
    if (config["seed"] != RANDOM_SEED or config["target"] != TARGET_COLUMN
            or config["fit_partition"] != "train" or config["threshold_partition"] != "validation"
            or config["purge_days"] != TEMPORAL_PURGE_DAYS
            or config["baseline"]["strategy"] != "most_frequent" or len(config["models"]) != 6):
        raise ValueError("Frozen protocol differs from the development protocol.")
    for family, label in FAMILIES.items():
        for exp in ("A", "B"):
            entry = config["models"][f"{label} {exp}"]
            if (entry["family"] != family or entry["experiment"] != exp
                    or {"random_state", "n_jobs"} & entry["parameters"].keys()
                    or not 0 <= entry["threshold"] <= 1
                    or config["preprocessing"][exp] != preprocessing_groups(features[exp])):
                raise ValueError("Inconsistent frozen pipeline or threshold.")
    return config


def frozen_pipeline(config: dict, name: str) -> tuple[Pipeline, list[str], float]:
    """Return a fresh pipeline, ordered input names and its fixed positive cutoff."""
    entry = config["models"][name]
    columns = config["features"][entry["experiment"]]
    model = build_pipeline(entry["family"], columns, entry["parameters"])
    return model, columns, entry["threshold"]
