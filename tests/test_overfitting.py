"""Tests for auditor.diagnostics."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from sklearn.ensemble import RandomForestClassifier

from auditor.diagnostics import audit_overfitting


def test_overfitting_and_underfitting_detection() -> None:
    overfit = audit_overfitting(
        train_score=0.99,
        val_score=0.72,
        baseline_score=0.50,
        cv_scores=[0.71, 0.73, 0.70, 0.74],
    )
    assert overfit.metrics["is_overfitting"] is True
    assert any("overfitting" in f.title.lower() for f in overfit.checks[0].findings)

    underfit = audit_overfitting(
        train_score=0.52,
        val_score=0.51,
        baseline_score=0.50,
    )
    assert underfit.metrics["is_underfitting"] is True
    assert any("underfitting" in f.title.lower() for f in underfit.checks[0].findings)


def test_learning_curve_with_model(tmp_path: Path) -> None:
    rng = np.random.default_rng(42)
    X = rng.normal(0, 1, size=(60, 4))
    y = (X[:, 0] > 0).astype(int)
    clf = RandomForestClassifier(n_estimators=10, max_depth=3, random_state=42).fit(X[:40], y[:40])

    res = audit_overfitting(
        model=clf,
        X_train=X[:40],
        y_train=y[:40],
        X_test=X[40:],
        y_test=y[40:],
        task_type="classification",
        output_dir=tmp_path,
    )
    assert res.checks[0].executed is True
    assert len(res.artifacts) == 1
    assert any("small training sample size" in f.title.lower() for f in res.checks[0].findings)
