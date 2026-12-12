"""Shared finding, check, and audit result schema with JSON serialization."""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

SCHEMA_VERSION = "1.0.0"
TOOL_VERSION = "1.0.0"


class Severity(str, Enum):
    """Finding severity levels."""

    CRITICAL = "CRITICAL"
    HIGH = "HIGH"
    MEDIUM = "MEDIUM"
    LOW = "LOW"
    INFORMATIONAL = "INFORMATIONAL"


class Confidence(str, Enum):
    """Confidence levels for findings."""

    HIGH = "HIGH"
    MEDIUM = "MEDIUM"
    LOW = "LOW"


class Category(str, Enum):
    """Epistemic category of a finding."""

    MEASURED_FACT = "MEASURED_FACT"
    STATISTICAL_OBSERVATION = "STATISTICAL_OBSERVATION"
    SUSPECTED_PROBLEM = "SUSPECTED_PROBLEM"
    UNVERIFIED_ASSUMPTION = "UNVERIFIED_ASSUMPTION"


class LeakageStatus(str, Enum):
    """Status for leakage findings."""

    CONFIRMED = "CONFIRMED"
    POTENTIAL = "POTENTIAL"


VALID_SEVERITIES = {s.value for s in Severity}
VALID_CONFIDENCES = {c.value for c in Confidence}
VALID_CATEGORIES = {cat.value for cat in Category}
VALID_LEAKAGE_STATUSES = {st.value for st in LeakageStatus}


def _normalize_enum(value: str | Enum) -> str:
    """Convert an Enum or string to its string value."""
    return value.value if isinstance(value, Enum) else str(value)


def sanitize_for_json(obj: Any) -> Any:
    """Recursively convert numpy, pandas, Path, and non-finite floats for JSON."""
    if obj is None or isinstance(obj, (bool, str)):
        return obj
    if isinstance(obj, Enum):
        return obj.value
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        val = float(obj)
        if math.isnan(val) or math.isinf(val):
            return None
        return val
    if isinstance(obj, int):
        return obj
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, np.ndarray):
        return [sanitize_for_json(item) for item in obj.tolist()]
    if isinstance(obj, pd.Timestamp):
        return obj.isoformat()
    if isinstance(obj, pd.Series):
        return sanitize_for_json(obj.to_dict())
    if isinstance(obj, dict):
        return {str(k): sanitize_for_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, set)):
        return [sanitize_for_json(item) for item in obj]
    return str(obj)


@dataclass
class Finding:
    """A single structured audit finding with concrete evidence."""

    id: str
    module: str
    title: str
    severity: str
    confidence: str
    category: str
    evidence: dict[str, Any] = field(default_factory=dict)
    explanation: str = ""
    recommendation: str = ""
    limitations: str = ""
    status: str | None = None

    def __post_init__(self) -> None:
        self.severity = _normalize_enum(self.severity)
        self.confidence = _normalize_enum(self.confidence)
        self.category = _normalize_enum(self.category)
        if self.status is not None:
            self.status = _normalize_enum(self.status)

        if self.severity not in VALID_SEVERITIES:
            raise ValueError(f"Invalid severity '{self.severity}'. Must be one of {sorted(VALID_SEVERITIES)}.")
        if self.confidence not in VALID_CONFIDENCES:
            raise ValueError(f"Invalid confidence '{self.confidence}'. Must be one of {sorted(VALID_CONFIDENCES)}.")
        if self.category not in VALID_CATEGORIES:
            raise ValueError(f"Invalid category '{self.category}'. Must be one of {sorted(VALID_CATEGORIES)}.")
        if self.status is not None and self.status not in VALID_LEAKAGE_STATUSES:
            raise ValueError(
                f"Invalid status '{self.status}'. Must be one of {sorted(VALID_LEAKAGE_STATUSES)} or None."
            )

    def to_dict(self) -> dict[str, Any]:
        """Serialize finding to a JSON-safe dictionary."""
        return sanitize_for_json(asdict(self))

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Finding:
        """Construct a Finding from a dictionary."""
        return cls(
            id=data["id"],
            module=data["module"],
            title=data["title"],
            severity=data["severity"],
            confidence=data["confidence"],
            category=data["category"],
            evidence=data.get("evidence", {}),
            explanation=data.get("explanation", ""),
            recommendation=data.get("recommendation", ""),
            limitations=data.get("limitations", ""),
            status=data.get("status"),
        )


@dataclass
class CheckResult:
    """Execution outcome and findings for a single audit check."""

    check_name: str
    executed: bool
    passed: bool | None = None
    skipped_reason: str | None = None
    findings: list[Finding] = field(default_factory=list)

    def __post_init__(self) -> None:
        if not self.executed:
            if self.passed is not None:
                raise ValueError(
                    f"Check '{self.check_name}' did not execute (executed=False), so passed must be None."
                )
            if not self.skipped_reason:
                raise ValueError(
                    f"Check '{self.check_name}' did not execute (executed=False), so skipped_reason is required."
                )

    def to_dict(self) -> dict[str, Any]:
        """Serialize check result to a JSON-safe dictionary."""
        return {
            "check_name": self.check_name,
            "executed": self.executed,
            "passed": self.passed,
            "skipped_reason": self.skipped_reason,
            "findings": [f.to_dict() for f in self.findings],
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> CheckResult:
        """Construct a CheckResult from a dictionary."""
        return cls(
            check_name=data["check_name"],
            executed=bool(data["executed"]),
            passed=data.get("passed"),
            skipped_reason=data.get("skipped_reason"),
            findings=[Finding.from_dict(f) for f in data.get("findings", [])],
        )


@dataclass
class AuditResult:
    """Top-level audit output validated against the shared schema."""

    schema_version: str = SCHEMA_VERSION
    tool_version: str = TOOL_VERSION
    timestamp: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    project_info: dict[str, Any] = field(default_factory=dict)
    config_used: dict[str, Any] = field(default_factory=dict)
    checks: list[CheckResult] = field(default_factory=list)
    metrics: dict[str, Any] = field(default_factory=dict)
    artifacts: list[str] = field(default_factory=list)
    limitations: list[str] = field(default_factory=list)

    @property
    def all_findings(self) -> list[Finding]:
        """Return all findings across all checks."""
        items: list[Finding] = []
        for chk in self.checks:
            items.extend(chk.findings)
        return items

    def ensure_unique_finding_ids(self) -> None:
        """Suffix repeated finding IDs (-2, -3, ...) so each ID is unique within a report.

        The first occurrence keeps its stable rule ID, so IDs stay searchable and suppressible.
        """
        seen: dict[str, int] = {}
        for finding in self.all_findings:
            count = seen.get(finding.id, 0) + 1
            seen[finding.id] = count
            if count > 1:
                finding.id = f"{finding.id}-{count}"

    @property
    def executed_checks(self) -> list[CheckResult]:
        """Return checks that actually executed."""
        return [c for c in self.checks if c.executed]

    @property
    def skipped_checks(self) -> list[CheckResult]:
        """Return checks that did not execute."""
        return [c for c in self.checks if not c.executed]

    def to_dict(self) -> dict[str, Any]:
        """Serialize the full AuditResult to a JSON-safe dictionary."""
        return {
            "schema_version": self.schema_version,
            "tool_version": self.tool_version,
            "timestamp": self.timestamp,
            "project_info": sanitize_for_json(self.project_info),
            "config_used": sanitize_for_json(self.config_used),
            "checks": [c.to_dict() for c in self.checks],
            "metrics": sanitize_for_json(self.metrics),
            "artifacts": sanitize_for_json(self.artifacts),
            "limitations": sanitize_for_json(self.limitations),
        }

    def to_json(self, indent: int = 2) -> str:
        """Serialize the AuditResult to a valid JSON string (disallowing NaN)."""
        return json.dumps(self.to_dict(), indent=indent, allow_nan=False)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> AuditResult:
        """Construct and validate an AuditResult from a dictionary."""
        return cls(
            schema_version=data["schema_version"],
            tool_version=data["tool_version"],
            timestamp=data["timestamp"],
            project_info=data.get("project_info", {}),
            config_used=data.get("config_used", {}),
            checks=[CheckResult.from_dict(c) for c in data.get("checks", [])],
            metrics=data.get("metrics", {}),
            artifacts=data.get("artifacts", []),
            limitations=data.get("limitations", []),
        )


def validate_audit_result_dict(data: dict[str, Any]) -> list[str]:
    """Validate a raw dictionary against the AuditResult schema.

    Returns a list of validation error messages (empty list means valid).
    """
    errors: list[str] = []
    required_top = ["schema_version", "tool_version", "timestamp", "project_info", "config_used", "checks", "metrics"]
    for key in required_top:
        if key not in data:
            errors.append(f"Missing required top-level key: '{key}'")

    if "checks" in data and not isinstance(data["checks"], list):
        errors.append("'checks' must be a list.")
        return errors

    for idx, chk in enumerate(data.get("checks", [])):
        if not isinstance(chk, dict):
            errors.append(f"checks[{idx}] must be a dict.")
            continue
        if "check_name" not in chk:
            errors.append(f"checks[{idx}] missing 'check_name'.")
        if "executed" not in chk or not isinstance(chk["executed"], bool):
            errors.append(f"checks[{idx}] missing boolean 'executed'.")
        elif not chk["executed"]:
            if chk.get("passed") is not None:
                errors.append(f"checks[{idx}] ('{chk.get('check_name')}') is not executed but has passed != None.")
            if not chk.get("skipped_reason"):
                errors.append(f"checks[{idx}] ('{chk.get('check_name')}') is not executed but lacks skipped_reason.")

        for f_idx, fnd in enumerate(chk.get("findings", [])):
            if not isinstance(fnd, dict):
                errors.append(f"checks[{idx}].findings[{f_idx}] must be a dict.")
                continue
            for f_req in ("id", "module", "title", "severity", "confidence", "category"):
                if f_req not in fnd:
                    errors.append(f"checks[{idx}].findings[{f_idx}] missing '{f_req}'.")
            if fnd.get("severity") not in VALID_SEVERITIES:
                errors.append(f"checks[{idx}].findings[{f_idx}] invalid severity '{fnd.get('severity')}'.")
            if fnd.get("confidence") not in VALID_CONFIDENCES:
                errors.append(f"checks[{idx}].findings[{f_idx}] invalid confidence '{fnd.get('confidence')}'.")
            if fnd.get("category") not in VALID_CATEGORIES:
                errors.append(f"checks[{idx}].findings[{f_idx}] invalid category '{fnd.get('category')}'.")
            if fnd.get("status") is not None and fnd.get("status") not in VALID_LEAKAGE_STATUSES:
                errors.append(f"checks[{idx}].findings[{f_idx}] invalid status '{fnd.get('status')}'.")

    return errors
