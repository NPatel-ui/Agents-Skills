"""Tests for auditor.leakage."""

from __future__ import annotations

import numpy as np
import pandas as pd

from auditor.leakage import analyze_code_leakage, audit_leakage
from auditor.schema import LeakageStatus


def test_leakage_duplicate_rows_and_group_and_temporal() -> None:
    train_df = pd.DataFrame(
        {
            "x1": [1.0, 2.0, 3.0, 4.0],
            "grp": ["A", "A", "B", "B"],
            "date": pd.to_datetime(["2024-01-01", "2024-01-02", "2024-01-03", "2024-01-10"]),
            "target": [0, 1, 0, 1],
        }
    )
    test_df = pd.DataFrame(
        {
            "x1": [1.0, 5.0],  # row 0 is exact feature duplicate of train row 0
            "grp": ["A", "C"],  # grp A overlaps
            "date": pd.to_datetime(["2024-01-01", "2024-01-05"]),  # row 0 exact dup; row 1 < train max 2024-01-10
            "target": [0, 1],
        }
    )
    res = audit_leakage(
        train_df=train_df,
        test_df=test_df,
        target_col="target",
        group_column="grp",
        time_column="date",
    )
    chk = res.checks[0]
    assert chk.executed is True
    assert chk.passed is False
    titles = {f.title: f for f in chk.findings}
    assert "Exact duplicate feature rows shared between train and test" in titles
    assert titles["Exact duplicate feature rows shared between train and test"].status == LeakageStatus.CONFIRMED.value
    assert "Group overlap across train and test in 'grp'" in titles
    assert "Temporal split overlap: train and test date ranges interleave" in titles
    t_overlap = titles["Temporal split overlap: train and test date ranges interleave"]
    t_impact = titles["Potential temporal leakage impact from interleaved date ranges"]
    assert t_overlap.status == LeakageStatus.CONFIRMED.value
    assert t_impact.status == LeakageStatus.POTENTIAL.value
    sev_rank = {"CRITICAL": 0, "HIGH": 1, "MEDIUM": 2, "LOW": 3, "INFORMATIONAL": 4}
    assert sev_rank[t_overlap.severity] >= sev_rank[t_impact.severity]


def test_high_correlation_never_confirmed_alone() -> None:
    rng = np.random.default_rng(42)
    y = rng.integers(0, 2, size=100)
    train_df = pd.DataFrame(
        {
            "normal_feat": rng.normal(0, 1, size=100),
            "post_outcome_leak": y.astype(float) + rng.normal(0, 0.01, size=100),
            "target": y,
        }
    )
    res = audit_leakage(train_df=train_df, target_col="target", task_type="classification")
    corr_findings = [f for f in res.checks[0].findings if "association" in f.title.lower()]
    assert len(corr_findings) == 1
    assert corr_findings[0].status == LeakageStatus.POTENTIAL.value


def test_ast_detects_scaler_fit_before_split() -> None:
    bad_code = """
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2)
"""
    findings = analyze_code_leakage(bad_code, file_label="bad_train.py")
    assert len(findings) >= 1
    assert findings[0].status == LeakageStatus.CONFIRMED.value
    assert findings[0].severity == "CRITICAL"
