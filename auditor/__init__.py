"""ML Model Auditor: local-first auditing engine for scikit-learn projects."""

from auditor.config import AuditConfig, load_config
from auditor.schema import (
    SCHEMA_VERSION,
    TOOL_VERSION,
    AuditResult,
    Category,
    CheckResult,
    Confidence,
    Finding,
    LeakageStatus,
    Severity,
)

__all__ = [
    "AuditConfig",
    "AuditResult",
    "Category",
    "CheckResult",
    "Confidence",
    "Finding",
    "LeakageStatus",
    "SCHEMA_VERSION",
    "Severity",
    "TOOL_VERSION",
    "load_config",
]
__version__ = TOOL_VERSION
