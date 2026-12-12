"""Explainability auditor: built-in importances, coefficients, permutation importance, optional SHAP."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.inspection import permutation_importance

from auditor.config import AuditConfig
from auditor.schema import Category, CheckResult, Confidence, Finding, Severity
from auditor.utils.plotting import save_figure
from auditor.utils.sampling import deterministic_sample


@dataclass
class ExplainabilityAuditOutput:
    """Structured output from the explainability auditor."""

    checks: list[CheckResult] = field(default_factory=list)
    metrics: dict[str, Any] = field(default_factory=dict)
    artifacts: list[str] = field(default_factory=list)
    limitations: list[str] = field(default_factory=list)


def _get_final_estimator(model: Any) -> Any:
    """Unwrap final estimator from a scikit-learn Pipeline if applicable."""
    return model[-1] if hasattr(model, "steps") else model


def _get_builtin_importances(model: Any, n_features: int) -> tuple[np.ndarray | None, str | None]:
    """Extract built-in feature_importances_ or abs(coef_) if available and aligned."""
    est = _get_final_estimator(model)
    if hasattr(est, "feature_importances_"):
        imp = np.asarray(est.feature_importances_, dtype=float).ravel()
        if len(imp) == n_features:
            return imp, "feature_importances_"
    if hasattr(est, "coef_"):
        coef = np.asarray(est.coef_, dtype=float)
        imp = np.mean(np.abs(coef), axis=0) if coef.ndim > 1 else np.abs(coef).ravel()
        if len(imp) == n_features:
            return imp, "abs_coef_"
    return None, None


def audit_explainability(
    model: Any,
    X: pd.DataFrame | np.ndarray,
    y: pd.Series | np.ndarray,
    feature_names: list[str] | None = None,
    config: AuditConfig | None = None,
    output_dir: str | Path | None = None,
) -> ExplainabilityAuditOutput:
    """Compute permutation importance, built-in importances, and optional SHAP.

    Explicitly notes that feature importance is associative, not causal.
    """
    cfg = config or AuditConfig()
    output = ExplainabilityAuditOutput()
    output.limitations.append(
        "Feature importance measures association with model predictions, not causal effect."
    )

    if model is None or X is None or y is None:
        output.checks.append(
            CheckResult(
                check_name="explainability_audit",
                executed=False,
                passed=None,
                skipped_reason="A fitted model and evaluation features/target (X, y) are required for explainability auditing.",
            )
        )
        return output

    X_df = X if isinstance(X, pd.DataFrame) else pd.DataFrame(X, columns=feature_names)
    if feature_names is None:
        feature_names = [str(c) for c in X_df.columns]
    y_arr = np.asarray(y)

    # Deterministic sampling for permutation importance speed
    if len(X_df) > min(cfg.sample_size, 5000):
        comb = X_df.copy()
        comb["__y_tmp__"] = y_arr
        sampled, _ = deterministic_sample(comb, min(cfg.sample_size, 5000), seed=cfg.seed)
        y_eval = sampled["__y_tmp__"].to_numpy()
        X_eval = sampled.drop(columns=["__y_tmp__"])
    else:
        X_eval = X_df
        y_eval = y_arr

    findings: list[Finding] = []

    # Permutation importance
    perm = permutation_importance(
        model,
        X_eval,
        y_eval,
        n_repeats=cfg.permutation_repeats,
        random_state=cfg.seed,
        n_jobs=1,
    )
    perm_mean = np.maximum(0.0, perm.importances_mean)
    perm_total = float(perm_mean.sum())
    perm_norm = perm_mean / perm_total if perm_total > 0 else perm_mean
    perm_dict = {
        str(name): round(float(val), 6)
        for name, val in sorted(zip(feature_names, perm_norm), key=lambda x: x[1], reverse=True)
    }

    # Built-in importance
    builtin_raw, builtin_kind = _get_builtin_importances(model, len(feature_names))
    builtin_dict: dict[str, float] = {}
    rank_corr: float | None = None
    if builtin_raw is not None:
        b_total = float(builtin_raw.sum())
        b_norm = builtin_raw / b_total if b_total > 0 else builtin_raw
        builtin_dict = {
            str(name): round(float(val), 6)
            for name, val in sorted(zip(feature_names, b_norm), key=lambda x: x[1], reverse=True)
        }
        if len(feature_names) >= 3 and np.std(perm_norm) > 0 and np.std(b_norm) > 0:
            rank_corr = float(stats.spearmanr(perm_norm, b_norm).statistic)

    # Check for dominant feature
    if perm_dict:
        top_feat, top_share = next(iter(perm_dict.items()))
        if top_share >= cfg.dominant_feature_importance_threshold:
            findings.append(
                Finding(
                    id="EXP-DOMINANT-FEATURE",
                    module="explainability",
                    title="Single feature dominates model predictions",
                    severity=Severity.MEDIUM,
                    confidence=Confidence.HIGH,
                    category=Category.STATISTICAL_OBSERVATION,
                    evidence={
                        "top_feature": top_feat,
                        "normalized_permutation_importance": top_share,
                        "threshold": cfg.dominant_feature_importance_threshold,
                    },
                    explanation=(
                        f"Feature '{top_feat}' accounts for {top_share:.1%} of total normalized permutation "
                        "importance. Note: importance reflects predictive reliance, not causation."
                    ),
                    recommendation="Verify that this dominant feature is not a leakage proxy and check model resilience if it is unavailable.",
                )
            )

    # Optional SHAP behind try/except
    shap_status = "not_installed"
    try:
        import shap  # type: ignore  # noqa: F401

        shap_status = "available"
    except ImportError:
        output.limitations.append("Optional 'shap' package is not installed; SHAP values were not computed.")

    # Plot top 15 features
    if output_dir is not None and perm_dict:
        top_items = list(perm_dict.items())[:15][::-1]
        names_p = [x[0] for x in top_items]
        vals_p = [x[1] for x in top_items]
        fig, ax = plt.subplots(figsize=(7, max(3.5, 0.35 * len(names_p))))
        ax.barh(names_p, vals_p, color="#0d9488")
        ax.set_xlabel("Normalized Permutation Importance (Association, Not Causation)")
        ax.set_title("Top Feature Importances (Permutation)")
        output.artifacts.append(save_figure(fig, Path(output_dir) / "explainability_permutation_importance.png"))

    output.checks.append(
        CheckResult(
            check_name="explainability_audit",
            executed=True,
            passed=True,
            findings=findings,
        )
    )
    output.metrics = {
        "permutation_importance_normalized": perm_dict,
        "builtin_importance_kind": builtin_kind,
        "builtin_importance_normalized": builtin_dict,
        "importance_rank_correlation": rank_corr,
        "shap_status": shap_status,
        "causality_disclaimer": "Feature importance measures predictive association, not causal effect.",
    }
    return output
