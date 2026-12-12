"""Data leakage detection (tabular, split, temporal, group, and AST static analysis)."""

from auditor.leakage.detector import LeakageAuditOutput, analyze_code_leakage, audit_leakage

__all__ = ["LeakageAuditOutput", "analyze_code_leakage", "audit_leakage"]
