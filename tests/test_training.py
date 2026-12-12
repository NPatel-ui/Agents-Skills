"""Tests for auditor.training."""

from __future__ import annotations

from auditor.schema import Category
from auditor.training import analyze_training_code, audit_training


def test_training_ast_flags_time_shuffle_and_missing_pipeline() -> None:
    code = """
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier

X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2)
clf = RandomForestClassifier()
clf.fit(X_tr, y_tr)
"""
    findings, summary = analyze_training_code(
        code, file_label="train.py", has_time_column=True, is_imbalanced=True
    )
    titles = {f.title for f in findings}
    assert "Random shuffling used on time-ordered data in train_test_split" in titles
    assert "Missing random_state in stochastic split or estimator calls" in titles
    assert "No scikit-learn Pipeline or ColumnTransformer detected" in titles
    assert summary["uses_pipeline"] is False


def test_training_no_code_reports_unverified_assumption() -> None:
    res = audit_training(source_paths=None)
    assert res.checks[0].executed is True
    assert res.checks[0].findings[0].category == Category.UNVERIFIED_ASSUMPTION.value
