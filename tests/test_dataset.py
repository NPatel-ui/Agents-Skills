"""Tests for auditor.dataset."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from auditor.config import AuditConfig
from auditor.dataset import audit_dataset


def test_dataset_auditor_detects_all_planted_issues(dirty_dataset: pd.DataFrame, tmp_path: Path) -> None:
    res = audit_dataset(
        dirty_dataset,
        config=AuditConfig(),
        target_col="target",
        task_type="classification",
        output_dir=tmp_path,
        split_name="train",
    )
    assert len(res.checks) == 1
    chk = res.checks[0]
    assert chk.executed is True
    assert chk.passed is False  # High missing, imbalance, inf

    titles = {f.title for f in chk.findings}
    assert "High missing value rate in columns" in titles
    assert "Exact duplicate rows detected" in titles
    assert "Duplicate columns with identical values" in titles
    assert "Constant columns with zero variance" in titles
    assert "Near-constant columns detected" in titles
    assert "Infinite values detected in numeric columns" in titles
    assert "Numeric values stored as strings/objects" in titles
    assert "Severe class imbalance in target" in titles

    assert res.metrics["n_rows"] == len(dirty_dataset)
    assert res.metrics["duplicate_rows"] == 3
    assert len(res.artifacts) >= 2


def test_dataset_auditor_empty_df() -> None:
    res = audit_dataset(pd.DataFrame())
    assert res.checks[0].executed is False
    assert res.checks[0].passed is None
    assert res.checks[0].skipped_reason is not None


def test_dataset_auditor_minor_missing_below_threshold() -> None:
    df = pd.DataFrame(
        {
            "wind": [1.0 if i >= 2 else float("nan") for i in range(100)],  # 2% < 5% threshold
            "target": list(range(100)),
        }
    )
    res = audit_dataset(df, config=AuditConfig(), target_col="target", task_type="regression")
    findings = {f.title: f for f in res.checks[0].findings}
    assert "Minor missing values below warning threshold (dataset)" in findings
    f = findings["Minor missing values below warning threshold (dataset)"]
    assert f.severity == "INFORMATIONAL"
    assert f.evidence["columns"]["wind"]["count"] == 2
