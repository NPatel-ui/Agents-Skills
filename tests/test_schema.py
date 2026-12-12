"""Tests for auditor.schema."""

from __future__ import annotations

import json

import numpy as np
import pytest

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


def test_finding_validation_and_serialization() -> None:
    finding = Finding(
        id="LEAK-001",
        module="leakage",
        title="Duplicate rows across train and test",
        severity=Severity.HIGH,
        confidence=Confidence.HIGH,
        category=Category.MEASURED_FACT,
        status=LeakageStatus.CONFIRMED,
        evidence={"overlap_count": np.int64(5), "ratio": np.float64(0.125)},
        explanation="Exact row hashes appear in both splits.",
        recommendation="Deduplicate before splitting.",
    )
    d = finding.to_dict()
    assert d["severity"] == "HIGH"
    assert d["status"] == "CONFIRMED"
    assert isinstance(d["evidence"]["overlap_count"], int)
    assert isinstance(d["evidence"]["ratio"], float)


def test_finding_invalid_severity_raises() -> None:
    with pytest.raises(ValueError, match="Invalid severity"):
        Finding(
            id="X-1",
            module="test",
            title="Bad",
            severity="EXTREME",
            confidence="HIGH",
            category="MEASURED_FACT",
        )


def test_skipped_check_cannot_be_passed() -> None:
    with pytest.raises(ValueError, match="passed must be None"):
        CheckResult(check_name="calib", executed=False, passed=True, skipped_reason="No proba")

    with pytest.raises(ValueError, match="skipped_reason is required"):
        CheckResult(check_name="calib", executed=False, passed=None)


def test_audit_result_json_roundtrip_and_nan_handling() -> None:
    check = CheckResult(
        check_name="dataset_quality",
        executed=True,
        passed=True,
        findings=[],
    )
    skipped = CheckResult(
        check_name="shap_explainability",
        executed=False,
        passed=None,
        skipped_reason="shap not installed",
    )
    res = AuditResult(
        project_info={"name": "demo"},
        config_used={"seed": 42},
        checks=[check, skipped],
        metrics={"accuracy": 0.91, "bad_nan": float("nan")},
        limitations=["No model object provided."],
    )
    raw_json = res.to_json()
    parsed = json.loads(raw_json)
    assert parsed["metrics"]["bad_nan"] is None
    errors = validate_audit_result_dict(parsed)
    assert errors == []

    reloaded = AuditResult.from_dict(parsed)
    assert len(reloaded.checks) == 2
    assert reloaded.skipped_checks[0].check_name == "shap_explainability"
