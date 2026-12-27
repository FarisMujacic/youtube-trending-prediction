import numpy as np
import pandas as pd
import pytest

from src.development import FAMILIES, METRICS
from src.final_evaluation import logistic_coefficients, paired_comparison


def test_paired_comparison_reports_signed_b_minus_a_for_every_metric():
    rows = []
    for label in FAMILIES.values():
        for experiment, value in (("A", .4), ("B", .6)):
            rows.append({"model": f"{label} {experiment}", **{metric: value for metric in METRICS}})
    comparison = paired_comparison(pd.DataFrame(rows)).set_index("family")
    assert set(comparison.index) == set(FAMILIES.values())
    assert np.allclose(comparison.filter(like="B_minus_A_").to_numpy(), .2)


def test_logistic_coefficients_reject_misaligned_feature_names():
    class Prep:
        def get_feature_names_out(self): return np.array(["one", "two"])
    class Estimator:
        coef_ = np.array([[1.]])
    fitted = {name: [Prep(), Estimator()] for name in ("Logistic Regression A", "Logistic Regression B")}
    with pytest.raises(ValueError, match="alignment"):
        logistic_coefficients(fitted, {})
