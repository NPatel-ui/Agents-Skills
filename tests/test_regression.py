"""Tests for auditor.regression."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from auditor.regression import audit_regression


def test_regression_good_model_with_plots(tmp_path: Path) -> None:
    rng = np.random.default_rng(42)
    y_true = np.linspace(10, 100, 80)
    y_pred = y_true + rng.normal(0, 2.0, size=80)

    res = audit_regression(y_true, y_pred, n_features=3, output_dir=tmp_path)
    assert res.checks[0].executed is True
    assert res.checks[0].passed is True
    assert res.metrics["r2"] > 0.95
    assert res.metrics["adjusted_r2"] is not None
    assert res.metrics["dummy_baseline"]["rmse_skill"] > 0.8
    assert len(res.artifacts) == 3


def test_regression_constant_predictions_and_zero_mape() -> None:
    y_true = np.array([0.0, 10.0, 20.0, 30.0, 40.0])
    y_pred = np.full(5, 20.0)

    res = audit_regression(y_true, y_pred)
    assert res.checks[0].passed is False
    assert res.metrics["mape_zero_targets_excluded"] == 1
    titles = {f.title for f in res.checks[0].findings}
    assert "Model outputs constant or near-constant predictions" in titles
    assert "Model does not meaningfully outperform mean-predictor baseline" in titles


def test_regression_outliers_and_bias() -> None:
    y_true = np.array([10.0] * 30 + [100.0])
    y_pred = np.array([5.0] * 31)  # systematic bias + extreme outlier at index 30

    res = audit_regression(y_true, y_pred)
    titles = {f.title for f in res.checks[0].findings}
    assert "Systematic prediction bias detected in residuals" in titles
    assert "Extreme residual outliers / influential observations detected" in titles
