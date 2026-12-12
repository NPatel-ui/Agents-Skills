"""Overfitting, underfitting, CV stability, and learning curve diagnostics."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import accuracy_score, f1_score, r2_score
from sklearn.model_selection import learning_curve

from auditor.config import AuditConfig
from auditor.schema import Category, CheckResult, Confidence, Finding, Severity
from auditor.utils.plotting import save_figure


@dataclass
class OverfittingAuditOutput:
    """Structured output from the overfitting/underfitting detector."""

    checks: list[CheckResult] = field(default_factory=list)
    metrics: dict[str, Any] = field(default_factory=dict)
    artifacts: list[str] = field(default_factory=list)
    limitations: list[str] = field(default_factory=list)


def _extract_complexity_indicators(model: Any) -> dict[str, Any]:
    """Extract interpretable complexity indicators from a fitted sklearn estimator/Pipeline."""
    est = model[-1] if hasattr(model, "steps") else model
    indicators: dict[str, Any] = {"estimator_type": type(est).__name__}
    for attr in ("n_estimators", "max_depth", "min_samples_leaf", "C", "alpha", "n_features_in_"):
        if hasattr(est, attr):
            val = getattr(est, attr)
            if isinstance(val, (int, float, np.integer, np.floating)) or val is None:
                indicators[attr] = val
    return indicators


def audit_overfitting(
    train_score: float | None = None,
    val_score: float | None = None,
    baseline_score: float | None = None,
    metric_name: str = "score",
    cv_scores: list[float] | np.ndarray | None = None,
    model: Any = None,
    X_train: pd.DataFrame | np.ndarray | None = None,
    y_train: pd.Series | np.ndarray | None = None,
    X_test: pd.DataFrame | np.ndarray | None = None,
    y_test: pd.Series | np.ndarray | None = None,
    n_features: int | None = None,
    task_type: str = "classification",
    config: AuditConfig | None = None,
    output_dir: str | Path | None = None,
) -> OverfittingAuditOutput:
    """Assess overfitting, underfitting, CV variance, and learning curves.

    Judges train-validation gap relative to CV standard deviation and baseline lift,
    never using a single arbitrary accuracy cutoff.
    """
    cfg = config or AuditConfig()
    output = OverfittingAuditOutput()
    findings: list[Finding] = []

    # Compute train/val scores from model if not explicitly passed
    if model is not None and train_score is None and X_train is not None and y_train is not None:
        tr_pred = model.predict(X_train)
        if task_type == "classification":
            metric_name = "f1_macro"
            train_score = float(f1_score(y_train, tr_pred, average="macro", zero_division=0))
        else:
            metric_name = "r2"
            train_score = float(r2_score(y_train, tr_pred))

    if model is not None and val_score is None and X_test is not None and y_test is not None:
        te_pred = model.predict(X_test)
        if task_type == "classification":
            metric_name = "f1_macro"
            val_score = float(f1_score(y_test, te_pred, average="macro", zero_division=0))
        else:
            metric_name = "r2"
            val_score = float(r2_score(y_test, te_pred))

    if train_score is None or val_score is None:
        output.checks.append(
            CheckResult(
                check_name="overfitting_diagnostics",
                executed=False,
                passed=None,
                skipped_reason="Both train and validation/test scores (or a fitted model with train/test data) are required.",
            )
        )
        return output

    gap = float(train_score - val_score)
    cv_mean = float(np.mean(cv_scores)) if cv_scores is not None and len(cv_scores) > 0 else None
    cv_std = float(np.std(cv_scores, ddof=1)) if cv_scores is not None and len(cv_scores) > 1 else 0.0

    # Dynamic gap threshold relative to CV variance
    dynamic_gap_threshold = max(cfg.overfit_min_gap, cfg.overfit_gap_cv_std_multiplier * cv_std)

    is_overfitting = gap > dynamic_gap_threshold
    is_underfitting = False
    if baseline_score is not None:
        train_lift = train_score - baseline_score
        val_lift = val_score - baseline_score
        if train_lift < cfg.baseline_min_lift and val_lift < cfg.baseline_min_lift:
            is_underfitting = True

    if is_overfitting:
        sev = Severity.HIGH if gap > max(0.15, 3.0 * cv_std) else Severity.MEDIUM
        findings.append(
            Finding(
                id="DIAG-OVERFIT",
                module="diagnostics",
                title="Train-validation gap indicates overfitting",
                severity=sev,
                confidence=Confidence.HIGH if cv_scores is not None else Confidence.MEDIUM,
                category=Category.STATISTICAL_OBSERVATION,
                evidence={
                    "metric": metric_name,
                    "train_score": round(train_score, 4),
                    "val_score": round(val_score, 4),
                    "gap": round(gap, 4),
                    "cv_std": round(cv_std, 4),
                    "gap_threshold": round(dynamic_gap_threshold, 4),
                },
                explanation=(
                    f"Training {metric_name} ({train_score:.3f}) exceeds validation/test {metric_name} "
                    f"({val_score:.3f}) by {gap:.3f}, which exceeds the variance-adjusted threshold "
                    f"({dynamic_gap_threshold:.3f})."
                ),
                recommendation="Increase regularization, prune tree depth/complexity, add more training data, or reduce noisy features.",
            )
        )

    if is_underfitting:
        findings.append(
            Finding(
                id="DIAG-UNDERFIT",
                module="diagnostics",
                title="Both train and validation scores are poor relative to baseline (underfitting)",
                severity=Severity.HIGH,
                confidence=Confidence.HIGH,
                category=Category.MEASURED_FACT,
                evidence={
                    "metric": metric_name,
                    "train_score": round(train_score, 4),
                    "val_score": round(val_score, 4),
                    "baseline_score": round(baseline_score, 4) if baseline_score is not None else None,
                    "min_lift": cfg.baseline_min_lift,
                },
                explanation=(
                    f"Both train ({train_score:.3f}) and validation ({val_score:.3f}) scores fail to exceed "
                    f"the dummy baseline ({baseline_score:.3f}) by {cfg.baseline_min_lift:.2f}."
                ),
                recommendation="Increase model capacity, engineer stronger features, or relax excessive regularization.",
            )
        )

    if cv_scores is not None and len(cv_scores) > 1 and cv_std > cfg.fold_variance_threshold:
        findings.append(
            Finding(
                id="DIAG-CV-VARIANCE",
                module="diagnostics",
                title="High fold-to-fold cross-validation variance",
                severity=Severity.MEDIUM,
                confidence=Confidence.HIGH,
                category=Category.STATISTICAL_OBSERVATION,
                evidence={
                    "cv_mean": round(cv_mean, 4) if cv_mean is not None else None,
                    "cv_std": round(cv_std, 4),
                    "threshold": cfg.fold_variance_threshold,
                },
                explanation=f"CV score standard deviation ({cv_std:.3f}) exceeds {cfg.fold_variance_threshold:.3f}, indicating sensitivity to data splits.",
                recommendation="Check for small sample size, outliers, or missing stratification/grouping.",
            )
        )

    complexity = _extract_complexity_indicators(model) if model is not None else {}
    n_train_samples = int(len(X_train)) if X_train is not None else None
    resolved_n_features = n_features
    if resolved_n_features is None and X_train is not None and hasattr(X_train, "shape") and len(X_train.shape) == 2:
        resolved_n_features = int(X_train.shape[1])

    if n_train_samples is not None:
        complexity["n_train_samples"] = n_train_samples
    if resolved_n_features is not None:
        complexity["n_features"] = resolved_n_features
    if (
        n_train_samples is not None
        and resolved_n_features is not None
        and resolved_n_features > 0
        and (n_train_samples / resolved_n_features) < cfg.min_samples_per_feature
    ):
        ratio = n_train_samples / resolved_n_features
        findings.append(
            Finding(
                id="DIAG-SMALL-SAMPLE",
                module="diagnostics",
                title="Small training sample size relative to feature count",
                severity=Severity.INFORMATIONAL,
                confidence=Confidence.HIGH,
                category=Category.MEASURED_FACT,
                evidence={
                    "n_train_samples": n_train_samples,
                    "n_features": resolved_n_features,
                    "samples_per_feature": round(ratio, 2),
                    "recommended_min_per_feature": cfg.min_samples_per_feature,
                },
                explanation=(
                    f"Training set has {n_train_samples} rows across {resolved_n_features} features "
                    f"({ratio:.1f} samples/feature, below {cfg.min_samples_per_feature}), increasing overfitting risk."
                ),
                recommendation="Prefer simpler/regularized models, reduce dimensionality, or collect more training rows.",
            )
        )

    # Optional learning curve (subsampled) when model & X_train/y_train available
    lc_summary: dict[str, Any] = {}
    if model is not None and X_train is not None and y_train is not None and len(X_train) >= 20:
        max_lc = min(len(X_train), 2000)
        if len(X_train) > max_lc:
            rng = np.random.default_rng(cfg.seed)
            idx = rng.choice(len(X_train), size=max_lc, replace=False)
            X_lc = X_train.iloc[idx] if isinstance(X_train, pd.DataFrame) else np.asarray(X_train)[idx]
            y_lc = y_train.iloc[idx] if isinstance(y_train, pd.Series) else np.asarray(y_train)[idx]
        else:
            X_lc, y_lc = X_train, y_train

        scoring = "f1_macro" if task_type == "classification" else "r2"
        try:
            train_sizes, tr_lc, val_lc = learning_curve(
                clone(model),
                X_lc,
                y_lc,
                cv=3,
                scoring=scoring,
                train_sizes=np.linspace(0.2, 1.0, 5),
                n_jobs=1,
            )
            lc_summary = {
                "train_sizes": train_sizes.tolist(),
                "train_mean": np.mean(tr_lc, axis=1).round(4).tolist(),
                "val_mean": np.mean(val_lc, axis=1).round(4).tolist(),
            }
            if output_dir is not None:
                fig, ax = plt.subplots(figsize=(6, 4))
                ax.plot(train_sizes, np.mean(tr_lc, axis=1), marker="o", label="Train")
                ax.plot(train_sizes, np.mean(val_lc, axis=1), marker="s", label="CV Validation")
                ax.set_xlabel("Training Examples")
                ax.set_ylabel(scoring)
                ax.set_title("Learning Curve (Subsampled)")
                ax.legend()
                output.artifacts.append(save_figure(fig, Path(output_dir) / "diagnostics_learning_curve.png"))
        except Exception as exc:
            output.limitations.append(f"Learning curve generation failed: {exc}")

    has_high = any(f.severity in {Severity.CRITICAL.value, Severity.HIGH.value} for f in findings)
    output.checks.append(
        CheckResult(
            check_name="overfitting_diagnostics",
            executed=True,
            passed=not has_high,
            findings=findings,
        )
    )
    output.metrics = {
        "metric_name": metric_name,
        "train_score": train_score,
        "val_score": val_score,
        "train_val_gap": gap,
        "baseline_score": baseline_score,
        "cv_mean": cv_mean,
        "cv_std": cv_std,
        "is_overfitting": is_overfitting,
        "is_underfitting": is_underfitting,
        "complexity_indicators": complexity,
        "learning_curve": lc_summary,
    }
    return output
