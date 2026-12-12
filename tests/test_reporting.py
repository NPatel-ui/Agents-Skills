"""Tests for auditor.reporting."""

from __future__ import annotations

import json
from pathlib import Path

from auditor.reporting import generate_reports
from auditor.schema import (
    AuditResult,
    Category,
    CheckResult,
    Confidence,
    Finding,
    LeakageStatus,
    Severity,
    validate_audit_result_dict,
)


def test_generate_reports_valid_json_and_14_sections(tmp_path: Path) -> None:
    finding = Finding(
        id="LEAK-001",
        module="leakage",
        title="Confirmed train-test duplicate overlap",
        severity=Severity.CRITICAL,
        confidence=Confidence.HIGH,
        category=Category.MEASURED_FACT,
        status=LeakageStatus.CONFIRMED,
        evidence={"overlap": 12},
        explanation="12 identical rows in train and test.",
        recommendation="Deduplicate before splitting.",
    )
    res = AuditResult(
        project_info={"name": "test_proj", "task": "classification"},
        config_used={"seed": 42},
        checks=[
            CheckResult(check_name="leakage_detection", executed=True, passed=False, findings=[finding]),
            CheckResult(
                check_name="explainability_audit",
                executed=False,
                passed=None,
                skipped_reason="No model provided.",
            ),
        ],
        metrics={"classification": {"split_name": "test", "accuracy": 0.92, "macro_f1": 0.88, "balanced_accuracy": 0.89, "dummy_baseline": {"accuracy": 0.5}}},
        limitations=["Model object not provided."],
    )

    json_path, md_path = generate_reports(res, tmp_path)
    assert json_path.exists()
    assert md_path.exists()

    parsed = json.loads(json_path.read_text(encoding="utf-8"))
    assert validate_audit_result_dict(parsed) == []

    md_text = md_path.read_text(encoding="utf-8")
    for idx in range(1, 15):
        assert f"## {idx}. " in md_text
    assert "INCOMPLETE AUDIT WARNING" in md_text
    assert "Confirmed train-test duplicate overlap" in md_text
    assert "LEAK-001" in md_text


def test_regression_scale_interpretation_in_markdown(tmp_path: Path) -> None:
    res = AuditResult(
        project_info={"name": "reg_proj", "task": "regression"},
        config_used={"seed": 42},
        checks=[CheckResult(check_name="regression_performance", executed=True, passed=True)],
        metrics={
            "regression": {
                "split_name": "test",
                "rmse": 10.0,
                "mae": 8.0,
                "r2": 0.77,
                "target_mean": 60.0,
                "target_std": 20.0,
                "rmse_pct_of_mean": 16.67,
                "rmse_pct_of_std": 50.0,
                "mae_pct_of_mean": 13.33,
                "mae_pct_of_std": 40.0,
                "dummy_baseline": {"rmse": 20.0, "mae": 16.0, "rmse_skill": 0.5},
            }
        },
    )
    _, md_path = generate_reports(res, tmp_path)
    md_text = md_path.read_text(encoding="utf-8")
    assert "Regression Scale Interpretation" in md_text
    assert "RMSE is 10.00 target units" in md_text
    assert "50.0% of target std" in md_text


def test_reports_use_relative_artifacts_lf_endings_and_unique_ids(tmp_path) -> None:
    from auditor.reporting import generate_reports
    from auditor.schema import AuditResult, CheckResult, Category, Confidence, Finding, Severity

    def mk() -> Finding:
        return Finding(
            id="DATA-DUP-ROWS-TRAIN", module="dataset", title="t", severity=Severity.LOW,
            confidence=Confidence.HIGH, category=Category.MEASURED_FACT, evidence={"k": 1},
            explanation="e", recommendation="r",
        )

    result = AuditResult(
        checks=[CheckResult(check_name="c", executed=True, passed=False, findings=[mk(), mk()])],
        artifacts=[str(tmp_path / "plot.png"), "C:\\Users\\someone\\Desktop\\other.png"],
    )
    json_path, md_path = generate_reports(result, output_dir=tmp_path)
    for path in (json_path, md_path):
        raw = path.read_bytes()
        assert b"\r" not in raw
        assert b"Users" not in raw and b"Desktop" not in raw
    ids = [f.id for f in result.all_findings]
    assert len(ids) == len(set(ids))
    assert result.artifacts == ["plot.png", "other.png"]
