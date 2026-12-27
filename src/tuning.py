"""Training-only feature comparison and matched searches for Notebook 06."""

from __future__ import annotations

import json
import warnings

import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.model_selection import GridSearchCV, ParameterGrid, ParameterSampler
from threadpoolctl import threadpool_limits

from src.config import EXPERIMENT_FEATURES, RANDOM_SEED, TARGET_COLUMN
from src.development import (
    FAMILIES, build_pipeline, check_features, estimator_parameters, positive_probability,
)
from src.evaluation import binary_classification_metrics
from src.models import default_classifiers
from src.splitting import expanding_folds

REDUNDANT = {"title_word_count", "publication_is_weekend", "engagement_rate"}
SPACES = {
    "logistic_regression": {"C": [0.01, 0.1, 1, 10, 100], "class_weight": [None, "balanced"]},
    "random_forest": {
        "n_estimators": [100, 200, 300, 500], "max_depth": [None, 5, 10, 15, 20],
        "min_samples_split": [2, 5, 10], "min_samples_leaf": [1, 2, 4, 8],
        "max_features": ["sqrt", "log2"], "class_weight": [None, "balanced"],
    },
    "gradient_boosting": {
        "n_estimators": [50, 100, 150, 200], "learning_rate": [0.01, 0.05, 0.1, 0.2],
        "max_depth": [2, 3, 4], "min_samples_split": [2, 5, 10],
        "min_samples_leaf": [1, 2, 4], "subsample": [0.8, 1.0],
    },
}


def candidates(family: str) -> list[dict]:
    """Keep the project default first and sample the same alternatives for A and B."""
    space = SPACES[family]
    if family == "logistic_regression":
        default = {"C": 1.0, "class_weight": None}
        sampled = ParameterGrid(space)
        count = len(sampled)
    else:
        estimator = default_classifiers()[family]
        default = {key: estimator.get_params()[key] for key in space}
        sampled = ParameterSampler(space, n_iter=13, random_state=RANDOM_SEED)
        count = 13
    return ([default] + [p for p in sampled if p != default])[:count]


def _score(model, x, y) -> dict[str, float]:
    return binary_classification_metrics(y, positive_probability(model, x))[0]


def compare_candidates(
    train: pd.DataFrame, features: dict[str, list[str]], *, defaults_only: bool = False
) -> pd.DataFrame:
    """Evaluate complete pipelines on one shared list of positional training folds."""
    check_features(features)
    folds, _ = expanding_folds(train)
    tables = []
    with warnings.catch_warnings(), threadpool_limits(limits=1):
        warnings.simplefilter("error", ConvergenceWarning)
        for family, label in FAMILIES.items():
            options = candidates(family)
            if defaults_only:
                options = options[:1]
            grid = [
                {f"model__{k}": [v] for k, v in estimator_parameters(family, p).items()}
                for p in options
            ]
            for experiment in ("A", "B"):
                columns = features[experiment]
                search = GridSearchCV(
                    build_pipeline(family, columns), grid, scoring=_score, cv=folds,
                    error_score="raise", n_jobs=1, refit=False,
                )
                search.fit(train[columns], train[TARGET_COLUMN])
                table = pd.DataFrame({
                    "model": f"{label} {experiment}", "experiment": experiment,
                    "candidate": range(len(options)),
                    "parameters": [json.dumps(p, sort_keys=True) for p in options],
                })
                for key, values in search.cv_results_.items():
                    if key.startswith("rank_") or key.startswith("param"):
                        continue
                    if not np.isfinite(values).all():
                        raise ValueError(f"Non-finite CV result for {family} {key}")
                    # sklearn calls inner validation scores 'test' even in training CV.
                    table[key.replace("_test_", "_")] = values
                tables.append(table)
    return pd.concat(tables, ignore_index=True)


def select_features(train: pd.DataFrame) -> tuple[dict[str, list[str]], pd.DataFrame]:
    """Prefer a simpler paired design only if each experiment loses at most .002 AP."""
    designs = {
        key: {e: [x for x in names if x not in excluded]
              for e, names in EXPERIMENT_FEATURES.items()}
        for key, excluded in (("full", set()), ("reduced", REDUNDANT))
    }
    tables = []
    for design, features in designs.items():
        table = compare_candidates(train, features, defaults_only=True)
        table["design"] = design
        table["raw_features"] = table.experiment.map({e: len(v) for e, v in features.items()})
        tables.append(table)
    result = pd.concat(tables, ignore_index=True)
    means = result.groupby(["design", "experiment"]).mean_average_precision.mean().unstack()
    choice = "reduced" if (means.loc["reduced"] >= means.loc["full"] - 0.002).all() else "full"
    result["selected"] = result.design.eq(choice)
    return designs[choice], result


def best_candidates(table: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, dict]]:
    """Maximize mean AP, then F1 at 0.50, then prefer the earliest candidate."""
    ordered = table.sort_values(
        ["mean_average_precision", "mean_f1", "candidate"], ascending=[False, False, True]
    )
    best = ordered.drop_duplicates("model").set_index("model").loc[table.model.unique()]
    return best, best.parameters.map(json.loads).to_dict()
