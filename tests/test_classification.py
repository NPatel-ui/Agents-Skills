"""Tests for auditor.classification."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from auditor.classification import audit_classification


def test_binary_strong_classifier_with_proba(tmp_path: Path) -> None:
    y_true = np.array([0, 0, 0, 0, 1, 1, 1, 1] * 5)
    y_pred = y_true.copy()
    y_pred[0] = 1
    y_proba = np.where(y_true == 1, 0.9, 0.1)
    y_proba[0] = 0.6

    res = audit_classification(y_true, y_pred, y_proba=y_proba, output_dir=tmp_path)
    assert res.checks[0].executed is True
    assert res.checks[0].passed is True
    assert res.checks[1].executed is True
    assert res.metrics["accuracy"] > 0.9
    assert res.metrics["probability_metrics"]["roc_auc"] > 0.9
    assert len(res.artifacts) == 3


def test_imbalanced_poor_classifier_without_proba() -> None:
    y_true = np.array([0] * 95 + [1] * 5)
    y_pred = np.zeros(100, dtype=int)  # predicts all majority

    res = audit_classification(y_true, y_pred, y_proba=None)
    assert res.checks[1].executed is False
    assert res.checks[1].passed is None
    findings = {f.title: f for f in res.checks[0].findings}
    assert "Accuracy is misleading under class imbalance" in findings
    assert findings["Accuracy is misleading under class imbalance"].severity == "HIGH"
    assert "Zero or near-zero positive-class recall" in findings
    assert findings["Zero or near-zero positive-class recall"].severity == "HIGH"
    assert "Model performs near or below majority-class baseline" in findings
    assert "Suspiciously near-perfect test performance detected" not in findings


def test_near_perfect_performance_flagged_potential() -> None:
    y_true = np.array([0, 1] * 25)
    y_pred = y_true.copy()
    y_proba = np.where(y_true == 1, 0.99, 0.01)

    res = audit_classification(y_true, y_pred, y_proba=y_proba)
    findings = {f.title: f for f in res.checks[0].findings}
    assert "Suspiciously near-perfect test performance detected" in findings
    f = findings["Suspiciously near-perfect test performance detected"]
    assert f.status == "POTENTIAL"
    assert f.confidence == "LOW"
    assert "dummy_accuracy" in f.evidence


def test_multiclass_classifier() -> None:
    y_true = np.array([0, 1, 2, 0, 1, 2, 0, 1, 2])
    y_pred = np.array([0, 1, 2, 0, 2, 2, 0, 1, 1])
    y_proba = np.array(
        [
            [0.8, 0.1, 0.1],
            [0.1, 0.8, 0.1],
            [0.1, 0.1, 0.8],
            [0.7, 0.2, 0.1],
            [0.1, 0.4, 0.5],
            [0.1, 0.2, 0.7],
            [0.9, 0.05, 0.05],
            [0.1, 0.7, 0.2],
            [0.1, 0.6, 0.3],
        ]
    )
    res = audit_classification(y_true, y_pred, y_proba=y_proba)
    assert res.metrics["is_binary"] is False
    assert "roc_auc_ovr_macro" in res.metrics["probability_metrics"]
