"""One-time frozen final evaluation and interpretation helpers."""

from __future__ import annotations

import json
import platform
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import sklearn
from sklearn.dummy import DummyClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import precision_recall_curve, roc_curve

from src.config import RANDOM_SEED, TARGET_COLUMN
from src.development import BASELINE, COUNTS, FAMILIES, METRICS, positive_probability
from src.evaluation import binary_classification_metrics
from src.features import add_engagement_features, add_metadata_features
from src.freezing import frozen_pipeline, load_frozen
from src.splitting import assert_valid_splits


def load_partitioned_rows(modeling_path: Path, split_path: Path) -> pd.DataFrame:
    """Load the frozen split and verify exact one-to-one alignment before evaluation."""
    rows = pd.read_csv(modeling_path, dtype={"video_id": "string"}, parse_dates=["first_trending_date"])
    split = pd.read_csv(split_path, dtype={"video_id": "string", "split": "string"},
                        parse_dates=["first_trending_date"])
    assert_valid_splits(split, split["split"])
    if not rows["video_id"].is_unique or set(rows["video_id"]) != set(split["video_id"]):
        raise ValueError("Modeling rows do not exactly match the frozen split definition.")
    merged = rows.merge(split, on=["video_id", "first_trending_date"], validate="one_to_one")
    if not pd.to_datetime(merged["trending_date"]).eq(merged["first_trending_date"]).all():
        raise ValueError("Predictors must come from the first observed Trending day.")
    return add_engagement_features(add_metadata_features(merged))


def evaluate_frozen(rows: pd.DataFrame, config: dict) -> tuple[pd.DataFrame, pd.DataFrame, dict, dict]:
    """Fit on train only and evaluate fixed decisions once on test."""
    train, test = rows.loc[rows.split.eq("train")], rows.loc[rows.split.eq("test")]
    if set(train[TARGET_COLUMN]) != {0, 1} or set(test[TARGET_COLUMN]) != {0, 1}:
        raise ValueError("Both final fit and test partitions require both classes.")
    fitted, scores, records, matrices = {}, {}, {}, []
    specifications = [(BASELINE, DummyClassifier(strategy="most_frequent"), [], 0.5)]
    for name in config["models"]:
        model, columns, threshold = frozen_pipeline(config, name)
        specifications.append((name, model, columns, threshold))
    for name, model, columns, threshold in specifications:
        x_train = train[columns] if columns else np.zeros((len(train), 1))
        x_test = test[columns] if columns else np.zeros((len(test), 1))
        started = perf_counter(); model.fit(x_train, train[TARGET_COLUMN]); fitted_at = perf_counter()
        probability = positive_probability(model, x_test); predicted_at = perf_counter()
        metrics, matrix = binary_classification_metrics(test[TARGET_COLUMN], probability, threshold=threshold)
        records[name] = {**metrics, **dict(zip(COUNTS, matrix.ravel())), "threshold": threshold,
                         "fit_seconds": fitted_at-started, "prediction_seconds": predicted_at-fitted_at,
                         "experiment": "baseline" if not columns else config["models"][name]["experiment"]}
        matrices.extend({"model": name, "actual": actual, "predicted": predicted, "count": int(matrix[actual, predicted])}
                        for actual in (0, 1) for predicted in (0, 1))
        fitted[name], scores[name] = model, probability
    return pd.DataFrame.from_dict(records, orient="index").rename_axis("model").reset_index(), pd.DataFrame(matrices), fitted, scores


def paired_comparison(results: pd.DataFrame) -> pd.DataFrame:
    indexed = results.set_index("model")
    records = []
    for label in FAMILIES.values():
        row = {"family": label}
        for metric in METRICS:
            row[f"A_{metric}"] = indexed.loc[f"{label} A", metric]
            row[f"B_{metric}"] = indexed.loc[f"{label} B", metric]
            row[f"B_minus_A_{metric}"] = row[f"B_{metric}"] - row[f"A_{metric}"]
        records.append(row)
    return pd.DataFrame(records)


def validation_vs_test(results: pd.DataFrame, config: dict) -> pd.DataFrame:
    test = results.set_index("model")
    records = []
    for name, entry in config["models"].items():
        for metric in METRICS:
            records.append({"model": name, "metric": metric, "validation": entry["validation"][metric],
                            "test": test.loc[name, metric], "test_minus_validation": test.loc[name, metric]-entry["validation"][metric]})
    return pd.DataFrame(records)


def curve_tables(test: pd.DataFrame, scores: dict[str, np.ndarray]) -> tuple[pd.DataFrame, pd.DataFrame]:
    roc_rows, pr_rows = [], []
    y = test[TARGET_COLUMN]
    for name, score in scores.items():
        fpr, tpr, thresholds = roc_curve(y, score)
        roc_rows.extend({"model": name, "fpr": a, "tpr": b, "threshold": c} for a,b,c in zip(fpr,tpr,thresholds))
        precision, recall, thresholds = precision_recall_curve(y, score)
        padded = np.r_[thresholds, np.nan]
        pr_rows.extend({"model": name, "precision": a, "recall": b, "threshold": c} for a,b,c in zip(precision,recall,padded))
    return pd.DataFrame(roc_rows), pd.DataFrame(pr_rows)


def logistic_coefficients(fitted: dict, config: dict) -> pd.DataFrame:
    records = []
    for name in ("Logistic Regression A", "Logistic Regression B"):
        model = fitted[name]
        names = model[0].get_feature_names_out()
        values = model[-1].coef_.ravel()
        if len(names) != len(values): raise ValueError("Coefficient feature-name alignment failed.")
        records.extend({"model": name, "feature": feature, "coefficient": value, "absolute_coefficient": abs(value)}
                       for feature, value in zip(names, values))
    return pd.DataFrame(records).sort_values(["model", "absolute_coefficient"], ascending=[True, False])


def permutation_table(fitted: dict, rows: pd.DataFrame, config: dict) -> pd.DataFrame:
    """Use the predefined validation holdout; never use importance to alter models."""
    validation = rows.loc[rows.split.eq("validation")]
    records = []
    for name, entry in config["models"].items():
        if entry["family"] == "logistic_regression": continue
        columns = config["features"][entry["experiment"]]
        result = permutation_importance(fitted[name], validation[columns], validation[TARGET_COLUMN],
            scoring="average_precision", n_repeats=10, random_state=RANDOM_SEED, n_jobs=1)
        records.extend({"model": name, "partition": "validation", "feature": feature,
                        "importance_mean": mean, "importance_std": std}
                       for feature, mean, std in zip(columns, result.importances_mean, result.importances_std))
    return pd.DataFrame(records).sort_values(["model", "importance_mean"], ascending=[True, False])


def error_summary(rows: pd.DataFrame, config: dict, scores: dict[str, np.ndarray]) -> pd.DataFrame:
    test = rows.loc[rows.split.eq("test")].copy().reset_index(drop=True)
    records = []
    for name, entry in config["models"].items():
        predicted = (scores[name] >= entry["threshold"]).astype(int)
        state = np.select([(test[TARGET_COLUMN].eq(0)&(predicted==1)), (test[TARGET_COLUMN].eq(1)&(predicted==0))], ["false_positive","false_negative"], default="correct")
        work = test.assign(error_type=state, publication_lag_band=pd.cut(test.publication_lag_days, [-1,1,3,7,np.inf], labels=["0-1","2-3","4-7","8+"]))
        for dimension in ("overall", "category_id", "publication_lag_band", "engagement_availability"):
            if dimension == "overall": groups = [("all", work)]
            elif dimension == "engagement_availability": groups = work.assign(_g=np.where(work.ratings_disabled.fillna(False)|work.comments_disabled.fillna(False),"disabled","available")).groupby("_g", observed=True)
            else: groups = work.groupby(dimension, observed=True)
            for group, part in groups:
                counts = part.error_type.value_counts()
                records.append({"model": name, "dimension": dimension, "group": str(group), "n": len(part),
                    "false_positive": int(counts.get("false_positive",0)), "false_negative": int(counts.get("false_negative",0)), "correct": int(counts.get("correct",0))})
    return pd.DataFrame(records)


def metadata(rows: pd.DataFrame, config: dict) -> dict:
    return {"protocol": "frozen one-time final evaluation", "seed": RANDOM_SEED, "python": platform.python_version(),
            "sklearn": sklearn.__version__, "fit_partition": "train", "evaluation_partition": "test",
            "interpretation_partition": "validation for permutation importance; test for descriptive errors",
            "partition_counts": rows.split.value_counts().to_dict(), "target_counts_by_partition": rows.groupby("split")[TARGET_COLUMN].value_counts().unstack(fill_value=0).to_dict(orient="index"),
            "features": config["features"], "post_test_tuning": False}


def write_json(path: Path, value: dict) -> None:
    path.write_text(json.dumps(value, indent=2, default=str, allow_nan=False)+"\n", encoding="utf-8")
