"""Synthetic checks for the pitch's precision-recall metrics."""

import pytest

from src.config import PRIMARY_METRICS, SECONDARY_METRICS
from src.evaluation import binary_classification_metrics


def test_trapezoidal_pr_auc_is_reported_separately_from_average_precision() -> None:
    metrics, matrix = binary_classification_metrics([0, 1], [0.9, 0.8])

    assert metrics.keys() == set(PRIMARY_METRICS + SECONDARY_METRICS)
    assert metrics["average_precision"] == pytest.approx(0.5)
    assert metrics["pr_auc"] == pytest.approx(0.25)
    assert matrix.tolist() == [[0, 1], [0, 1]]


def test_majority_positive_predictions_receive_no_specificity_credit() -> None:
    metrics, matrix = binary_classification_metrics([0, 1, 1, 1], [1, 1, 1, 1])
    assert metrics["recall"] == pytest.approx(1.0)
    assert metrics["f1"] == pytest.approx(6 / 7)
    assert metrics["specificity"] == pytest.approx(0.0)
    assert metrics["balanced_accuracy"] == pytest.approx(0.5)
    assert matrix.tolist() == [[0, 1], [0, 3]]
