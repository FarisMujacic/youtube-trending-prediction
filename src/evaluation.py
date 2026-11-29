"""Consistent binary-classification evaluation helpers."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    auc,
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)

from src.config import DEFAULT_CLASSIFICATION_THRESHOLD


def binary_classification_metrics(
    y_true: object,
    y_score: object,
    *,
    threshold: float = DEFAULT_CLASSIFICATION_THRESHOLD,
) -> tuple[dict[str, float], np.ndarray]:
    """Calculate agreed metrics and a 2x2 confusion matrix.

    Pass positive-class probabilities, or decision scores with an explicit
    compatible threshold. Select thresholds on development data. Average Precision
    and trapezoidal PR-AUC are reported separately. PR-AUC and ROC-AUC are marked
    unavailable for partitions containing a single class.
    """
    true = np.asarray(y_true)
    score = np.asarray(y_score, dtype=float)
    predicted = (score >= threshold).astype(int)
    has_both_classes = np.unique(true).size == 2
    pr_auc = float("nan")
    if has_both_classes:
        precision, recall, _ = precision_recall_curve(true, score)
        pr_auc = float(auc(recall, precision))
    matrix = confusion_matrix(true, predicted, labels=[0, 1])
    tn, fp = matrix[0]
    metrics = {
        "accuracy": float(accuracy_score(true, predicted)),
        "precision": float(precision_score(true, predicted, zero_division=0)),
        "recall": float(recall_score(true, predicted, zero_division=0)),
        "f1": float(f1_score(true, predicted, zero_division=0)),
        "average_precision": float(average_precision_score(true, score)),
        "pr_auc": pr_auc,
        "roc_auc": float(roc_auc_score(true, score))
        if has_both_classes
        else float("nan"),
        "balanced_accuracy": float(balanced_accuracy_score(true, predicted))
        if has_both_classes
        else float("nan"),
        "specificity": float(tn / (tn + fp)) if tn + fp else float("nan"),
    }
    return metrics, matrix

