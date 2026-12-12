"""Regression performance, baseline comparison, and residual diagnostics auditor."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.dummy import DummyRegressor
from sklearn.metrics import (
    explained_variance_score,
    mean_absolute_error,
    mean_squared_error,
    median_absolute_error,
    r2_score,
)

from auditor.config import AuditConfig
from auditor.schema import Category, CheckResult, Confidence, Finding, Severity
from auditor.utils.plotting import save_figure


@dataclass
class RegressionAuditOutput:
    """Structured output from the regression auditor."""

    checks: list[CheckResult] = field(default_factory=list)
    metrics: dict[str, Any] = field(default_factory=dict)
    artifacts: list[str] = field(default_factory=list)
    limitations: list[str] = field(default_factory=list)


def audit_regression(
    y_true: np.ndarray | pd.Series | list[Any],
    y_pred: np.ndarray | pd.Series | list[Any],
    n_features: int | None = None,
    y_train: np.ndarray | pd.Series | list[Any] | None = None,
    config: AuditConfig | None = None,
    output_dir: str | Path | None = None,
    split_name: str = "test",
) -> RegressionAuditOutput:
    """Audit regression predictions with scale-aware error metrics and residual diagnostics."""
    cfg = config or AuditConfig()
    output = RegressionAuditOutput()

    yt = np.asarray(y_true, dtype=float)
    yp = np.asarray(y_pred, dtype=float)
    valid_mask = np.isfinite(yt) & np.isfinite(yp)
    dropped = int((~valid_mask).sum())
    if dropped > 0:
        output.limitations.append(
            f"Dropped {dropped} non-finite (NaN/inf) rows when computing regression metrics."
        )
    yt = yt[valid_mask]
    yp = yp[valid_mask]

    if len(yt) < 3:
        output.checks.append(
            CheckResult(
                check_name="regression_performance",
                executed=False,
                passed=None,
                skipped_reason="Fewer than 3 finite samples available for regression audit.",
            )
        )
        return output

    findings: list[Finding] = []

    mae = float(mean_absolute_error(yt, yp))
    mse = float(mean_squared_error(yt, yp))
    rmse = float(np.sqrt(mse))
    r2 = float(r2_score(yt, yp))
    medae = float(median_absolute_error(yt, yp))
    evs = float(explained_variance_score(yt, yp))

    adj_r2: float | None = None
    if n_features is not None and len(yt) > n_features + 1:
        adj_r2 = float(1.0 - (1.0 - r2) * (len(yt) - 1) / (len(yt) - n_features - 1))
    elif n_features is None:
        output.limitations.append("Adjusted R2 was not computed because n_features was not provided.")

    # MAPE with explicit zero handling
    nonzero_mask = np.abs(yt) > 1e-12
    zero_count = int((~nonzero_mask).sum())
    if nonzero_mask.any():
        mape: float | None = float(np.mean(np.abs((yt[nonzero_mask] - yp[nonzero_mask]) / yt[nonzero_mask])) * 100.0)
    else:
        mape = None

    target_std = float(np.std(yt, ddof=0))
    target_mean = float(np.mean(yt))
    rmse_pct_std = float((rmse / target_std) * 100.0) if target_std > 1e-12 else None
    mae_pct_std = float((mae / target_std) * 100.0) if target_std > 1e-12 else None
    rmse_pct_mean = float((rmse / abs(target_mean)) * 100.0) if abs(target_mean) > 1e-12 else None
    mae_pct_mean = float((mae / abs(target_mean)) * 100.0) if abs(target_mean) > 1e-12 else None

    # Mean-predictor baseline
    dummy = DummyRegressor(strategy="mean")
    fit_y = np.asarray(y_train, dtype=float) if y_train is not None else yt
    fit_y = fit_y[np.isfinite(fit_y)]
    dummy.fit(np.zeros((len(fit_y), 1)), fit_y)
    dummy_pred = dummy.predict(np.zeros((len(yt), 1)))
    baseline_rmse = float(np.sqrt(mean_squared_error(yt, dummy_pred)))
    baseline_mae = float(mean_absolute_error(yt, dummy_pred))
    rmse_skill = float(1.0 - (rmse / baseline_rmse)) if baseline_rmse > 1e-12 else 0.0

    # Residual diagnostics
    residuals = yt - yp
    mean_residual = float(np.mean(residuals))
    std_residual = float(np.std(residuals, ddof=0))
    bias_ratio = float(abs(mean_residual) / target_std) if target_std > 1e-12 else 0.0

    if np.std(yp) < 1e-12:
        findings.append(
            Finding(
                id="REG-CONSTANT-PRED",
                module="regression",
                title="Model outputs constant or near-constant predictions",
                severity=Severity.HIGH,
                confidence=Confidence.HIGH,
                category=Category.MEASURED_FACT,
                evidence={"pred_std": float(np.std(yp)), "r2": round(r2, 4)},
                explanation="Predicted values have zero variance; the model is ignoring input features.",
                recommendation="Check feature preprocessing, target scaling, regularization strength, or underfitting.",
            )
        )

    if rmse_skill < cfg.baseline_min_lift:
        findings.append(
            Finding(
                id="REG-BELOW-BASELINE",
                module="regression",
                title="Model does not meaningfully outperform mean-predictor baseline",
                severity=Severity.HIGH,
                confidence=Confidence.HIGH,
                category=Category.MEASURED_FACT,
                evidence={
                    "rmse": round(rmse, 4),
                    "baseline_rmse": round(baseline_rmse, 4),
                    "rmse_skill": round(rmse_skill, 4),
                    "r2": round(r2, 4),
                },
                explanation=(
                    f"RMSE ({rmse:.4f}) vs mean-predictor baseline ({baseline_rmse:.4f}) yields skill "
                    f"{rmse_skill:.3f}, below {cfg.baseline_min_lift:.2f}."
                ),
                recommendation="Investigate feature relevance, non-linear relationships, or data quality issues.",
            )
        )

    if bias_ratio >= cfg.residual_bias_std_ratio:
        findings.append(
            Finding(
                id="REG-BIAS",
                module="regression",
                title="Systematic prediction bias detected in residuals",
                severity=Severity.MEDIUM,
                confidence=Confidence.HIGH,
                category=Category.STATISTICAL_OBSERVATION,
                evidence={
                    "mean_residual": round(mean_residual, 4),
                    "target_std": round(target_std, 4),
                    "bias_to_std_ratio": round(bias_ratio, 4),
                },
                explanation=(
                    f"Mean residual ({mean_residual:.4f}) is {bias_ratio:.1%} of target std, "
                    "indicating systematic under- or over-prediction."
                ),
                recommendation="Check for distribution shift between train and test, or missing intercept/calibration.",
            )
        )

    # Heteroscedasticity check: correlation between |residuals| and y_pred
    hetero_corr, hetero_p = 0.0, 1.0
    if np.std(yp) > 1e-12 and np.std(np.abs(residuals)) > 1e-12:
        res_corr = stats.spearmanr(np.abs(residuals), yp)
        hetero_corr = float(res_corr.statistic)
        hetero_p = float(res_corr.pvalue)
        if (
            abs(hetero_corr) >= cfg.heteroscedasticity_corr_threshold
            and hetero_p <= cfg.heteroscedasticity_pvalue_threshold
        ):
            findings.append(
                Finding(
                    id="REG-HETEROSCEDASTICITY",
                    module="regression",
                    title="Heteroscedasticity detected in residuals",
                    severity=Severity.MEDIUM,
                    confidence=Confidence.MEDIUM,
                    category=Category.STATISTICAL_OBSERVATION,
                    evidence={
                        "spearman_abs_res_vs_pred": round(hetero_corr, 4),
                        "p_value": round(hetero_p, 6),
                    },
                    explanation=(
                        f"Residual magnitude correlates with predicted values (Spearman r={hetero_corr:.3f}, "
                        f"p={hetero_p:.4g}), suggesting non-constant error variance."
                    ),
                    recommendation="Consider target transformation (e.g. log1p), weighted loss, or quantile regression.",
                )
            )

    # Influential / extreme residual observations
    influential_count = 0
    if std_residual > 1e-12:
        z_res = np.abs((residuals - mean_residual) / std_residual)
        influential_count = int((z_res > cfg.influential_residual_z).sum())
        if influential_count > 0:
            findings.append(
                Finding(
                    id="REG-INFLUENTIAL",
                    module="regression",
                    title="Extreme residual outliers / influential observations detected",
                    severity=Severity.LOW,
                    confidence=Confidence.MEDIUM,
                    category=Category.STATISTICAL_OBSERVATION,
                    evidence={
                        "extreme_residual_count": influential_count,
                        "z_threshold": cfg.influential_residual_z,
                        "max_abs_residual": float(np.max(np.abs(residuals))),
                    },
                    explanation=(
                        f"{influential_count} observation(s) have standardized residuals exceeding "
                        f"{cfg.influential_residual_z} sigma."
                    ),
                    recommendation="Inspect extreme-error rows for data entry errors or consider Huber/quantile loss.",
                )
            )

    # Plots
    if output_dir is not None:
        out_path = Path(output_dir)

        # Actual vs Predicted
        fig, ax = plt.subplots(figsize=(5.5, 4.5))
        ax.scatter(yt, yp, alpha=0.6, edgecolors="none", s=20)
        lo = min(float(np.min(yt)), float(np.min(yp)))
        hi = max(float(np.max(yt)), float(np.max(yp)))
        ax.plot([lo, hi], [lo, hi], linestyle="--", color="red", label="Ideal y=x")
        ax.set_xlabel("Actual")
        ax.set_ylabel("Predicted")
        ax.set_title(f"Actual vs Predicted ({split_name}, R2={r2:.3f})")
        ax.legend()
        output.artifacts.append(save_figure(fig, out_path / f"regression_{split_name}_actual_vs_pred.png"))

        # Residuals vs Predicted & Histogram
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))
        ax1.scatter(yp, residuals, alpha=0.6, edgecolors="none", s=20)
        ax1.axhline(0.0, linestyle="--", color="red")
        ax1.set_xlabel("Predicted")
        ax1.set_ylabel("Residual (y_true - y_pred)")
        ax1.set_title("Residuals vs Predicted")

        ax2.hist(residuals, bins=min(30, max(10, len(residuals) // 5)), color="#2563eb", alpha=0.8)
        ax2.axvline(0.0, linestyle="--", color="red")
        ax2.set_xlabel("Residual")
        ax2.set_ylabel("Frequency")
        ax2.set_title("Residual Distribution")
        output.artifacts.append(save_figure(fig, out_path / f"regression_{split_name}_residuals.png"))

        # Q-Q Plot
        fig, ax = plt.subplots(figsize=(5.5, 4.5))
        stats.probplot(residuals, dist="norm", plot=ax)
        ax.set_title(f"Residual Q-Q Plot ({split_name})")
        output.artifacts.append(save_figure(fig, out_path / f"regression_{split_name}_qq.png"))

    has_high = any(f.severity in {Severity.CRITICAL.value, Severity.HIGH.value} for f in findings)
    output.checks.append(
        CheckResult(
            check_name="regression_performance",
            executed=True,
            passed=not has_high,
            findings=findings,
        )
    )
    output.metrics = {
        "split_name": split_name,
        "n_samples": int(len(yt)),
        "mae": mae,
        "mse": mse,
        "rmse": rmse,
        "r2": r2,
        "adjusted_r2": adj_r2,
        "mape_percent": mape,
        "mape_zero_targets_excluded": zero_count,
        "median_absolute_error": medae,
        "explained_variance": evs,
        "target_mean": target_mean,
        "target_std": target_std,
        "rmse_pct_of_std": rmse_pct_std,
        "mae_pct_of_std": mae_pct_std,
        "rmse_pct_of_mean": rmse_pct_mean,
        "mae_pct_of_mean": mae_pct_mean,
        "dummy_baseline": {
            "strategy": "mean",
            "rmse": baseline_rmse,
            "mae": baseline_mae,
            "rmse_skill": rmse_skill,
        },
        "residuals": {
            "mean": mean_residual,
            "std": std_residual,
            "skew": float(stats.skew(residuals)) if std_residual > 1e-12 else 0.0,
            "kurtosis": float(stats.kurtosis(residuals)) if std_residual > 1e-12 else 0.0,
            "heteroscedasticity_spearman": hetero_corr,
            "heteroscedasticity_pvalue": hetero_p,
            "influential_outlier_count": influential_count,
        },
    }
    return output
