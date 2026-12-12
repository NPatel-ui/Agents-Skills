"""Model robustness and reliability auditor."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from auditor.config import AuditConfig
from auditor.schema import Category, CheckResult, Confidence, Finding, Severity


@dataclass
class RobustnessAuditOutput:
    """Structured output from the robustness auditor."""

    checks: list[CheckResult] = field(default_factory=list)
    metrics: dict[str, Any] = field(default_factory=dict)
    artifacts: list[str] = field(default_factory=list)
    limitations: list[str] = field(default_factory=list)


def audit_robustness(
    model: Any,
    X: pd.DataFrame | np.ndarray,
    task_type: str = "classification",
    config: AuditConfig | None = None,
) -> RobustnessAuditOutput:
    """Run basic robustness checks: determinism, noise perturbation sensitivity, and NaN handling."""
    cfg = config or AuditConfig()
    output = RobustnessAuditOutput()
    output.limitations.append(
        "Robustness checks test local Gaussian perturbation on numeric features and single-row NaN handling; "
        "they do not test adversarial attacks or long-term distribution drift."
    )

    if model is None or X is None:
        output.checks.append(
            CheckResult(
                check_name="robustness_reliability",
                executed=False,
                passed=None,
                skipped_reason="A fitted model and feature matrix X are required for robustness checks.",
            )
        )
        return output

    X_df = X.copy() if isinstance(X, pd.DataFrame) else pd.DataFrame(X)
    if len(X_df) > 2000:
        X_df = X_df.iloc[:2000].copy()

    findings: list[Finding] = []

    # 1. Prediction determinism
    pred_1 = np.asarray(model.predict(X_df))
    pred_2 = np.asarray(model.predict(X_df))
    deterministic = bool(np.array_equal(pred_1, pred_2))
    if not deterministic:
        findings.append(
            Finding(
                id="ROB-NONDETERMINISTIC",
                module="robustness",
                title="Non-deterministic predictions on identical inputs",
                severity=Severity.HIGH,
                confidence=Confidence.HIGH,
                category=Category.MEASURED_FACT,
                evidence={},
                explanation="Two consecutive model.predict() calls on identical inputs produced different outputs.",
                recommendation="Fix random seeds or disable stochastic inference behavior.",
            )
        )

    # 2. Sensitivity to small numeric noise
    rng = np.random.default_rng(cfg.seed)
    X_noisy = X_df.copy()
    numeric_cols = [
        c for c in X_df.columns if pd.api.types.is_numeric_dtype(X_df[c]) and not pd.api.types.is_bool_dtype(X_df[c])
    ]
    noise_sensitivity: float | None = None
    if numeric_cols:
        for col in numeric_cols:
            col_std = float(X_df[col].std(ddof=0))
            if np.isfinite(col_std) and col_std > 0:
                X_noisy[col] = X_df[col].to_numpy(dtype=float) + rng.normal(
                    0.0, cfg.noise_perturbation_scale * col_std, size=len(X_df)
                )
        pred_noisy = np.asarray(model.predict(X_noisy))
        if task_type == "classification":
            noise_sensitivity = float(np.mean(pred_1 != pred_noisy))
        else:
            p1_f = pred_1.astype(float)
            pn_f = pred_noisy.astype(float)
            denom = float(np.std(p1_f)) if np.std(p1_f) > 1e-12 else 1.0
            noise_sensitivity = float(np.sqrt(np.mean((p1_f - pn_f) ** 2)) / denom)

        if noise_sensitivity > cfg.noise_sensitivity_threshold:
            findings.append(
                Finding(
                    id="ROB-NOISE-SENSITIVITY",
                    module="robustness",
                    title="High prediction sensitivity to small numeric noise",
                    severity=Severity.MEDIUM,
                    confidence=Confidence.MEDIUM,
                    category=Category.STATISTICAL_OBSERVATION,
                    evidence={
                        "noise_scale_std_fraction": cfg.noise_perturbation_scale,
                        "sensitivity_score": round(noise_sensitivity, 4),
                        "threshold": cfg.noise_sensitivity_threshold,
                    },
                    explanation=(
                        f"Adding {cfg.noise_perturbation_scale:.1%} Gaussian noise changed predictions "
                        f"by {noise_sensitivity:.3f} (above threshold {cfg.noise_sensitivity_threshold})."
                    ),
                    recommendation="Consider regularization, smoothing, or ensemble averaging to stabilize decision boundaries.",
                )
            )

    # 3. Missing-value handling probe (on 1st row)
    handles_missing = True
    missing_error: str | None = None
    if numeric_cols:
        probe = X_df.iloc[[0]].copy()
        probe[numeric_cols[0]] = np.nan
        try:
            _ = model.predict(probe)
        except Exception as exc:
            handles_missing = False
            missing_error = f"{type(exc).__name__}: {exc}"
            findings.append(
                Finding(
                    id="ROB-MISSING-INPUT",
                    module="robustness",
                    title="Model fails on missing (NaN) input values",
                    severity=Severity.MEDIUM,
                    confidence=Confidence.HIGH,
                    category=Category.MEASURED_FACT,
                    evidence={"error": missing_error, "probed_column": str(numeric_cols[0])},
                    explanation="Passing a single NaN in a numeric feature caused model.predict() to raise an exception.",
                    recommendation="Include a SimpleImputer inside the scikit-learn Pipeline to handle missing values gracefully at inference time.",
                )
            )

    has_high = any(f.severity in {Severity.CRITICAL.value, Severity.HIGH.value} for f in findings)
    output.checks.append(
        CheckResult(
            check_name="robustness_reliability",
            executed=True,
            passed=not has_high,
            findings=findings,
        )
    )
    output.metrics = {
        "deterministic": deterministic,
        "noise_sensitivity": noise_sensitivity,
        "handles_missing_inputs": handles_missing,
        "missing_input_error": missing_error,
    }
    return output
