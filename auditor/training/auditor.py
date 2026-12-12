"""Static AST and configuration auditor for ML training pipelines."""

from __future__ import annotations

import ast
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from auditor.config import AuditConfig
from auditor.schema import Category, CheckResult, Confidence, Finding, Severity

SPLIT_CALLS = {
    "train_test_split",
    "StratifiedKFold",
    "KFold",
    "TimeSeriesSplit",
    "GroupKFold",
    "StratifiedGroupKFold",
    "GroupShuffleSplit",
    "ShuffleSplit",
}

PIPELINE_CALLS = {"Pipeline", "make_pipeline", "ColumnTransformer", "make_column_transformer"}
CV_TUNING_CALLS = {"GridSearchCV", "RandomizedSearchCV", "HalvingGridSearchCV", "cross_val_score", "cross_validate"}
RANDOM_STATE_CALLS = {
    "train_test_split",
    "KFold",
    "StratifiedKFold",
    "ShuffleSplit",
    "RandomForestClassifier",
    "RandomForestRegressor",
    "GradientBoostingClassifier",
    "GradientBoostingRegressor",
}


@dataclass
class TrainingAuditOutput:
    """Structured output from the training process auditor."""

    checks: list[CheckResult] = field(default_factory=list)
    metrics: dict[str, Any] = field(default_factory=dict)
    artifacts: list[str] = field(default_factory=list)
    limitations: list[str] = field(default_factory=list)


def _call_name(node: ast.Call) -> str:
    if isinstance(node.func, ast.Name):
        return node.func.id
    if isinstance(node.func, ast.Attribute):
        return node.func.attr
    return ""


def _kwarg_map(node: ast.Call) -> dict[str, ast.AST]:
    return {kw.arg: kw.value for kw in node.keywords if kw.arg is not None}


def analyze_training_code(
    source_code: str,
    file_label: str = "<source>",
    has_time_column: bool = False,
    is_imbalanced: bool = False,
) -> tuple[list[Finding], dict[str, Any]]:
    """Statically inspect a Python training script using `ast` (never executes code)."""
    findings: list[Finding] = []
    summary: dict[str, Any] = {
        "file": file_label,
        "splitters_found": [],
        "uses_pipeline": False,
        "uses_cv_tuning": False,
        "missing_random_state_calls": [],
    }

    try:
        tree = ast.parse(source_code)
    except SyntaxError as exc:
        findings.append(
            Finding(
                id="TRAIN-AST-ERR",
                module="training",
                title="Could not parse training script for static audit",
                severity=Severity.INFORMATIONAL,
                confidence=Confidence.LOW,
                category=Category.UNVERIFIED_ASSUMPTION,
                evidence={"file": file_label, "error": str(exc)},
                explanation="SyntaxError prevented AST inspection of the training script.",
                recommendation="Review splitting, stratification, and pipeline structure manually.",
            )
        )
        return findings, summary


    splitters: list[str] = []
    missing_rs: list[dict[str, Any]] = []

    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        cname = _call_name(node)
        kwargs = _kwarg_map(node)
        lineno = getattr(node, "lineno", 0)

        if cname in PIPELINE_CALLS:
            summary["uses_pipeline"] = True
        if cname in CV_TUNING_CALLS:
            summary["uses_cv_tuning"] = True
        if cname in SPLIT_CALLS:
            splitters.append(cname)

        if cname in RANDOM_STATE_CALLS and "random_state" not in kwargs:
            missing_rs.append({"call": cname, "line": lineno})

        if cname == "train_test_split":
            # Check shuffle on time-ordered data
            shuffle_node = kwargs.get("shuffle")
            shuffle_is_false = isinstance(shuffle_node, ast.Constant) and shuffle_node.value is False
            if has_time_column and not shuffle_is_false:
                findings.append(
                    Finding(
                        id="TRAIN-SHUFFLE-TIME",
                        module="training",
                        title="Random shuffling used on time-ordered data in train_test_split",
                        severity=Severity.HIGH,
                        confidence=Confidence.HIGH,
                        category=Category.MEASURED_FACT,
                        evidence={"file": file_label, "line": lineno, "shuffle": "default(True)/True"},
                        explanation=(
                            "`train_test_split` shuffles by default. On time-series/temporal data, random "
                            "splitting leaks future patterns into training."
                        ),
                        recommendation="Use chronological splitting (TimeSeriesSplit or shuffle=False after sorting by time).",
                    )
                )

            # Check stratify on imbalanced classification
            if is_imbalanced and not has_time_column and "stratify" not in kwargs:
                findings.append(
                    Finding(
                        id="TRAIN-NO-STRATIFY",
                        module="training",
                        title="Missing stratification in train_test_split for imbalanced target",
                        severity=Severity.MEDIUM,
                        confidence=Confidence.HIGH,
                        category=Category.MEASURED_FACT,
                        evidence={"file": file_label, "line": lineno},
                        explanation="Imbalanced classification split without `stratify=y` risks skewed class proportions in test.",
                        recommendation="Pass `stratify=y` to `train_test_split` or use `StratifiedKFold`.",
                    )
                )

    summary["splitters_found"] = sorted(set(splitters))
    summary["missing_random_state_calls"] = missing_rs

    if missing_rs:
        findings.append(
            Finding(
                id="TRAIN-NO-SEED",
                module="training",
                title="Missing random_state in stochastic split or estimator calls",
                severity=Severity.LOW,
                confidence=Confidence.HIGH,
                category=Category.MEASURED_FACT,
                evidence={"file": file_label, "calls": missing_rs},
                explanation="Calls without `random_state` produce non-deterministic splits or models across runs.",
                recommendation="Set an explicit integer `random_state` for reproducibility.",
            )
        )

    if not summary["uses_pipeline"]:
        findings.append(
            Finding(
                id="TRAIN-NO-PIPELINE",
                module="training",
                title="No scikit-learn Pipeline or ColumnTransformer detected",
                severity=Severity.MEDIUM,
                confidence=Confidence.MEDIUM,
                category=Category.SUSPECTED_PROBLEM,
                evidence={"file": file_label},
                explanation=(
                    "No `Pipeline` or `ColumnTransformer` was found in the training script. Manual step-by-step "
                    "preprocessing increases the risk of train-test leakage and train-serving skew."
                ),
                recommendation="Wrap preprocessing and estimation inside `sklearn.pipeline.Pipeline` / `ColumnTransformer`.",
            )
        )

    if not splitters:
        findings.append(
            Finding(
                id="TRAIN-NO-SPLIT",
                module="training",
                title="No train/validation split or CV splitter detected in script",
                severity=Severity.MEDIUM,
                confidence=Confidence.MEDIUM,
                category=Category.UNVERIFIED_ASSUMPTION,
                evidence={"file": file_label},
                explanation="Could not locate a standard scikit-learn splitter in the analyzed file.",
                recommendation="Ensure evaluation is performed on a held-out or cross-validated split appropriate to the data structure.",
            )
        )

    return findings, summary


def audit_training(
    source_paths: list[str | Path] | None = None,
    has_time_column: bool = False,
    is_imbalanced: bool = False,
    config: AuditConfig | None = None,
) -> TrainingAuditOutput:
    """Audit training process from Python source files (AST-only, no code execution)."""
    _ = config or AuditConfig()
    output = TrainingAuditOutput()

    if not source_paths:
        output.checks.append(
            CheckResult(
                check_name="training_process",
                executed=True,
                passed=True,
                findings=[
                    Finding(
                        id="TRAIN-000",
                        module="training",
                        title="Training script not provided; pipeline hygiene is unverified",
                        severity=Severity.INFORMATIONAL,
                        confidence=Confidence.LOW,
                        category=Category.UNVERIFIED_ASSUMPTION,
                        evidence={},
                        explanation=(
                            "No training Python script was supplied, so split strategy, random_state, "
                            "Pipeline usage, and preprocessing order could not be statically verified."
                        ),
                        recommendation="Provide --code <path/to/train.py> for static AST training-process auditing.",
                    )
                ],
            )
        )
        output.limitations.append(
            "Training process hygiene (split method, Pipeline usage, random_state) was not verified because no training script was provided."
        )
        return output

    all_findings: list[Finding] = []
    file_summaries: list[dict[str, Any]] = []
    for p_raw in source_paths:
        p = Path(p_raw)
        if p.exists() and p.is_file() and p.suffix == ".py":
            code = p.read_text(encoding="utf-8", errors="replace")
            fnds, summ = analyze_training_code(
                code,
                file_label=p.name,
                has_time_column=has_time_column,
                is_imbalanced=is_imbalanced,
            )
            all_findings.extend(fnds)
            file_summaries.append(summ)

    has_high = any(f.severity in {Severity.CRITICAL.value, Severity.HIGH.value} for f in all_findings)
    output.checks.append(
        CheckResult(
            check_name="training_process",
            executed=True,
            passed=not has_high,
            findings=all_findings,
        )
    )
    output.metrics = {"files_analyzed": len(file_summaries), "file_summaries": file_summaries}
    return output
