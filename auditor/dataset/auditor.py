"""Dataset quality, profiling, and distribution auditor."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from auditor.config import AuditConfig
from auditor.schema import Category, CheckResult, Confidence, Finding, Severity
from auditor.utils.plotting import save_figure
from auditor.utils.sampling import deterministic_sample


@dataclass
class DatasetAuditOutput:
    """Structured output returned by the dataset auditor."""

    checks: list[CheckResult] = field(default_factory=list)
    metrics: dict[str, Any] = field(default_factory=dict)
    artifacts: list[str] = field(default_factory=list)
    limitations: list[str] = field(default_factory=list)


def _detect_numeric_stored_as_string(series: pd.Series) -> float:
    """Return fraction of non-null string values that parse cleanly as floats."""
    non_null = series.dropna()
    if non_null.empty:
        return 0.0
    as_str = non_null.astype(str).str.strip()
    parsed = pd.to_numeric(as_str, errors="coerce")
    return float(parsed.notna().mean())


def _compute_outliers(series: pd.Series, config: AuditConfig) -> tuple[int, float]:
    """Count outliers in a numeric series using IQR or z-score."""
    clean = series.replace([np.inf, -np.inf], np.nan).dropna()
    if len(clean) < 4:
        return 0, 0.0

    if config.outlier_method == "iqr":
        q1 = float(clean.quantile(0.25))
        q3 = float(clean.quantile(0.75))
        iqr = q3 - q1
        if iqr == 0.0:
            return 0, 0.0
        lower = q1 - config.outlier_iqr_k * iqr
        upper = q3 + config.outlier_iqr_k * iqr
        mask = (clean < lower) | (clean > upper)
    else:
        std = float(clean.std(ddof=0))
        if std == 0.0:
            return 0, 0.0
        z = np.abs((clean - float(clean.mean())) / std)
        mask = z > config.outlier_zscore_threshold

    count = int(mask.sum())
    return count, float(count / len(clean))


def _find_duplicate_columns(df: pd.DataFrame) -> list[tuple[str, str]]:
    """Identify pairs of columns with identical series values."""
    dup_pairs: list[tuple[str, str]] = []
    cols = list(df.columns)
    seen_hashes: dict[int, list[str]] = {}
    for col in cols:
        h = int(pd.util.hash_pandas_object(df[col], index=False).sum())
        if h in seen_hashes:
            for existing in seen_hashes[h]:
                if df[col].equals(df[existing]):
                    dup_pairs.append((existing, str(col)))
            seen_hashes[h].append(str(col))
        else:
            seen_hashes[h] = [str(col)]
    return dup_pairs


def audit_dataset(
    df: pd.DataFrame,
    config: AuditConfig | None = None,
    target_col: str | None = None,
    task_type: str | None = None,
    output_dir: str | Path | None = None,
    split_name: str = "dataset",
) -> DatasetAuditOutput:
    """Run comprehensive data quality and profiling checks on a DataFrame.

    Never modifies the input DataFrame. Uses deterministic sampling when
    len(df) > config.sample_size for expensive profiling steps.
    """
    cfg = config or AuditConfig()
    output = DatasetAuditOutput()

    if df.empty:
        output.checks.append(
            CheckResult(
                check_name="dataset_profile",
                executed=False,
                passed=None,
                skipped_reason="Input DataFrame is empty (0 rows).",
            )
        )
        return output

    n_rows, n_cols = df.shape
    sampled_df, was_sampled = deterministic_sample(
        df, sample_size=cfg.sample_size, target_col=target_col, seed=cfg.seed
    )
    if was_sampled:
        output.limitations.append(
            f"Dataset ({n_rows} rows) exceeded sample_size={cfg.sample_size}; "
            f"expensive profiling checks ran on a deterministic sample of {len(sampled_df)} rows."
        )

    findings: list[Finding] = []

    # 1. Missing values per column
    missing_counts = df.isna().sum()
    missing_ratios = (missing_counts / n_rows).to_dict()
    high_missing_cols = {
        str(col): float(ratio)
        for col, ratio in missing_ratios.items()
        if ratio >= cfg.missing_high_ratio
    }
    warn_missing_cols = {
        str(col): float(ratio)
        for col, ratio in missing_ratios.items()
        if cfg.missing_warn_ratio <= ratio < cfg.missing_high_ratio
    }
    low_missing_cols = {
        str(col): {"count": int(missing_counts[col]), "ratio": round(float(ratio), 6)}
        for col, ratio in missing_ratios.items()
        if 0.0 < ratio < cfg.missing_warn_ratio
    }
    if high_missing_cols:
        findings.append(
            Finding(
                id=f"DATA-MISSING-HIGH-{split_name.upper()}",
                module="dataset",
                title="High missing value rate in columns",
                severity=Severity.HIGH,
                confidence=Confidence.HIGH,
                category=Category.MEASURED_FACT,
                evidence={"columns": high_missing_cols, "threshold": cfg.missing_high_ratio},
                explanation=(
                    f"{len(high_missing_cols)} column(s) exceed {cfg.missing_high_ratio:.0%} missing values."
                ),
                recommendation=(
                    "Investigate whether missingness is informative (MNAR/MAR), drop unusable columns, "
                    "or impute inside a scikit-learn Pipeline with missing-indicator flags."
                ),
            )
        )
    if warn_missing_cols:
        findings.append(
            Finding(
                id=f"DATA-MISSING-MODERATE-{split_name.upper()}",
                module="dataset",
                title="Moderate missing value rate in columns",
                severity=Severity.MEDIUM,
                confidence=Confidence.HIGH,
                category=Category.MEASURED_FACT,
                evidence={"columns": warn_missing_cols, "threshold": cfg.missing_warn_ratio},
                explanation=(
                    f"{len(warn_missing_cols)} column(s) have between "
                    f"{cfg.missing_warn_ratio:.0%} and {cfg.missing_high_ratio:.0%} missing values."
                ),
                recommendation="Add explicit imputation inside a scikit-learn Pipeline before model fitting.",
            )
        )
    if low_missing_cols:
        findings.append(
            Finding(
                id=f"DATA-MISSING-MINOR-{split_name.upper()}",
                module="dataset",
                title=f"Minor missing values below warning threshold ({split_name})",
                severity=Severity.INFORMATIONAL,
                confidence=Confidence.HIGH,
                category=Category.MEASURED_FACT,
                evidence={"columns": low_missing_cols, "warn_threshold": cfg.missing_warn_ratio},
                explanation=(
                    f"{len(low_missing_cols)} column(s) in {split_name} have non-zero missing values below "
                    f"the {cfg.missing_warn_ratio:.0%} warning threshold."
                ),
                recommendation="Include an imputer inside your Pipeline so inference handles occasional missing values safely.",
            )
        )

    # 2. Duplicate rows
    dup_row_count = int(sampled_df.duplicated().sum())
    dup_row_ratio = float(dup_row_count / len(sampled_df))
    if dup_row_count > 0:
        findings.append(
            Finding(
                id=f"DATA-DUP-ROWS-{split_name.upper()}",
                module="dataset",
                title="Exact duplicate rows detected",
                severity=Severity.HIGH if dup_row_ratio >= cfg.duplicate_row_high_ratio else Severity.MEDIUM,
                confidence=Confidence.HIGH,
                category=Category.MEASURED_FACT,
                evidence={
                    "duplicate_rows": dup_row_count,
                    "sample_rows": len(sampled_df),
                    "duplicate_ratio": round(dup_row_ratio, 6),
                },
                explanation=(
                    f"Found {dup_row_count} duplicate rows ({dup_row_ratio:.2%}). "
                    "Duplicates can inflate validation metrics if copies span train and test splits."
                ),
                recommendation="Verify whether duplicates are valid repeated observations or data collection errors; deduplicate prior to splitting if unintended.",
            )
        )

    # 3. Duplicate columns
    dup_cols = _find_duplicate_columns(sampled_df)
    if dup_cols:
        findings.append(
            Finding(
                id=f"DATA-DUP-COLS-{split_name.upper()}",
                module="dataset",
                title="Duplicate columns with identical values",
                severity=Severity.MEDIUM,
                confidence=Confidence.HIGH,
                category=Category.MEASURED_FACT,
                evidence={"duplicate_column_pairs": [list(p) for p in dup_cols]},
                explanation=f"Found {len(dup_cols)} pair(s) of columns with identical values.",
                recommendation="Drop redundant duplicate columns to avoid collinearity and diluted feature importances.",
            )
        )

    # 4. Per-column profiling: constant, near-constant, inf, dtype issues, outliers, describe
    constant_cols: list[str] = []
    near_constant_cols: dict[str, float] = {}
    inf_cols: dict[str, int] = {}
    numeric_as_str_cols: dict[str, float] = {}
    outlier_cols: dict[str, dict[str, Any]] = {}
    numeric_summary: dict[str, dict[str, Any]] = {}
    categorical_summary: dict[str, dict[str, Any]] = {}
    unique_counts: dict[str, int] = {}

    for col in df.columns:
        col_name = str(col)
        series = sampled_df[col]
        nunique = int(df[col].nunique(dropna=True))
        unique_counts[col_name] = nunique

        non_null = series.dropna()
        if nunique <= 1:
            constant_cols.append(col_name)
        elif not non_null.empty:
            top_freq = float(non_null.value_counts(normalize=True).iloc[0])
            if top_freq >= cfg.near_constant_ratio:
                near_constant_cols[col_name] = round(top_freq, 6)

        if pd.api.types.is_numeric_dtype(df[col]) and not pd.api.types.is_bool_dtype(df[col]):
            inf_count = int(np.isinf(series.to_numpy(dtype="float64", na_value=np.nan)).sum())
            if inf_count > 0:
                inf_cols[col_name] = inf_count

            clean = series.replace([np.inf, -np.inf], np.nan).dropna()
            if not clean.empty:
                desc = clean.describe(percentiles=[0.25, 0.5, 0.75])
                numeric_summary[col_name] = {
                    "count": int(desc["count"]),
                    "mean": float(desc["mean"]),
                    "std": float(desc["std"]) if not np.isnan(desc["std"]) else 0.0,
                    "min": float(desc["min"]),
                    "q25": float(desc["25%"]),
                    "median": float(desc["50%"]),
                    "q75": float(desc["75%"]),
                    "max": float(desc["max"]),
                }
                if col_name != target_col:
                    out_count, out_ratio = _compute_outliers(series, cfg)
                    if out_ratio >= cfg.outlier_warn_ratio:
                        outlier_cols[col_name] = {
                            "count": out_count,
                            "ratio": round(out_ratio, 6),
                            "method": cfg.outlier_method,
                        }
        else:
            parse_frac = _detect_numeric_stored_as_string(series)
            if parse_frac >= cfg.numeric_string_parse_fraction and not non_null.empty:
                numeric_as_str_cols[col_name] = round(parse_frac, 4)
            top_vals = non_null.astype(str).value_counts().head(5).to_dict()
            categorical_summary[col_name] = {
                "unique": nunique,
                "top_values": {str(k): int(v) for k, v in top_vals.items()},
            }

    if constant_cols:
        findings.append(
            Finding(
                id=f"DATA-CONSTANT-{split_name.upper()}",
                module="dataset",
                title="Constant columns with zero variance",
                severity=Severity.MEDIUM,
                confidence=Confidence.HIGH,
                category=Category.MEASURED_FACT,
                evidence={"columns": constant_cols},
                explanation=f"{len(constant_cols)} column(s) contain <= 1 unique non-null value.",
                recommendation="Remove constant columns; they carry no predictive signal.",
            )
        )
    if near_constant_cols:
        findings.append(
            Finding(
                id=f"DATA-NEAR-CONSTANT-{split_name.upper()}",
                module="dataset",
                title="Near-constant columns detected",
                severity=Severity.LOW,
                confidence=Confidence.HIGH,
                category=Category.MEASURED_FACT,
                evidence={"columns": near_constant_cols, "threshold": cfg.near_constant_ratio},
                explanation=f"{len(near_constant_cols)} column(s) are dominated by a single value (>= {cfg.near_constant_ratio:.0%}).",
                recommendation="Check whether the rare values represent critical anomalies or noise; consider dropping if uninformative.",
            )
        )
    if inf_cols:
        findings.append(
            Finding(
                id=f"DATA-INFINITE-{split_name.upper()}",
                module="dataset",
                title="Infinite values detected in numeric columns",
                severity=Severity.HIGH,
                confidence=Confidence.HIGH,
                category=Category.MEASURED_FACT,
                evidence={"columns": inf_cols},
                explanation=f"Found +/-inf values in {len(inf_cols)} numeric column(s), which breaks most scikit-learn estimators.",
                recommendation="Replace infinite values with NaN and handle via imputation or explicit clipping before training.",
            )
        )
    if numeric_as_str_cols:
        findings.append(
            Finding(
                id=f"DATA-NUMERIC-AS-STRING-{split_name.upper()}",
                module="dataset",
                title="Numeric values stored as strings/objects",
                severity=Severity.MEDIUM,
                confidence=Confidence.MEDIUM,
                category=Category.SUSPECTED_PROBLEM,
                evidence={"columns": numeric_as_str_cols},
                explanation=f"{len(numeric_as_str_cols)} object/string column(s) have >=90% numeric-parseable values.",
                recommendation="Cast these columns to numeric dtypes (e.g., pd.to_numeric) rather than one-hot encoding them as categories.",
            )
        )
    if outlier_cols:
        findings.append(
            Finding(
                id=f"DATA-OUTLIERS-{split_name.upper()}",
                module="dataset",
                title="Elevated outlier rate in numeric features",
                severity=Severity.LOW,
                confidence=Confidence.MEDIUM,
                category=Category.STATISTICAL_OBSERVATION,
                evidence={"columns": outlier_cols, "method": cfg.outlier_method},
                explanation=f"{len(outlier_cols)} numeric column(s) exceed {cfg.outlier_warn_ratio:.0%} outliers under {cfg.outlier_method.upper()}.",
                recommendation="Verify whether outliers are measurement errors or legitimate heavy-tailed values; consider RobustScaler or tree-based models.",
            )
        )

    # 5. Target / class balance check
    class_distribution: dict[str, Any] = {}
    if target_col and target_col in df.columns:
        target_series = df[target_col].dropna()
        is_clf = task_type == "classification" or (
            task_type is None
            and (
                pd.api.types.is_object_dtype(target_series)
                or pd.api.types.is_bool_dtype(target_series)
                or target_series.nunique() <= 20
            )
        )
        if is_clf and target_series.nunique() >= 2:
            counts = target_series.value_counts()
            pcts = (counts / len(target_series) * 100.0).round(2)
            majority_cls = str(counts.index[0])
            minority_cls = str(counts.index[-1])
            imbalance_ratio = float(counts.iloc[0] / max(1, counts.iloc[-1]))
            class_distribution = {
                "counts": {str(k): int(v) for k, v in counts.items()},
                "percentages": {str(k): float(v) for k, v in pcts.items()},
                "majority_class": majority_cls,
                "minority_class": minority_cls,
                "imbalance_ratio": round(imbalance_ratio, 3),
            }
            if imbalance_ratio >= cfg.imbalance_high_ratio:
                findings.append(
                    Finding(
                        id=f"DATA-IMBALANCE-SEVERE-{split_name.upper()}",
                        module="dataset",
                        title="Severe class imbalance in target",
                        severity=Severity.HIGH,
                        confidence=Confidence.HIGH,
                        category=Category.MEASURED_FACT,
                        evidence=class_distribution,
                        explanation=(
                            f"Majority-to-minority ratio is {imbalance_ratio:.2f}:1 "
                            f"({majority_cls} vs {minority_cls}). Accuracy alone will be misleading."
                        ),
                        recommendation="Use stratified splitting, class_weight='balanced' or resampling inside CV, and evaluate with PR-AUC, F1, and recall.",
                    )
                )
            elif imbalance_ratio >= cfg.imbalance_warn_ratio:
                findings.append(
                    Finding(
                        id=f"DATA-IMBALANCE-MODERATE-{split_name.upper()}",
                        module="dataset",
                        title="Moderate class imbalance in target",
                        severity=Severity.MEDIUM,
                        confidence=Confidence.HIGH,
                        category=Category.MEASURED_FACT,
                        evidence=class_distribution,
                        explanation=f"Majority-to-minority ratio is {imbalance_ratio:.2f}:1.",
                        recommendation="Ensure stratified train/test splitting and report balanced accuracy, F1, and PR-AUC.",
                    )
                )

    # Optional plots
    if output_dir is not None:
        out_path = Path(output_dir)
        nonzero_missing = {k: v for k, v in missing_ratios.items() if v > 0}
        if nonzero_missing:
            fig, ax = plt.subplots(figsize=(8, max(3, 0.35 * min(20, len(nonzero_missing)))))
            sorted_m = sorted(nonzero_missing.items(), key=lambda x: x[1], reverse=True)[:20]
            cols_plot = [x[0] for x in sorted_m][::-1]
            vals_plot = [x[1] * 100.0 for x in sorted_m][::-1]
            ax.barh(cols_plot, vals_plot, color="#d97706")
            ax.set_xlabel("Missing Values (%)")
            ax.set_title(f"Missing Values by Column ({split_name})")
            output.artifacts.append(save_figure(fig, out_path / f"dataset_{split_name}_missing.png"))

        if class_distribution:
            fig, ax = plt.subplots(figsize=(6, 4))
            counts_d = class_distribution["counts"]
            ax.bar(list(counts_d.keys()), list(counts_d.values()), color="#2563eb")
            ax.set_xlabel("Class")
            ax.set_ylabel("Count")
            ax.set_title(f"Target Class Distribution ({split_name})")
            output.artifacts.append(save_figure(fig, out_path / f"dataset_{split_name}_classes.png"))

    has_critical_or_high = any(f.severity in {Severity.CRITICAL.value, Severity.HIGH.value} for f in findings)
    output.checks.append(
        CheckResult(
            check_name=f"dataset_quality_{split_name}",
            executed=True,
            passed=not has_critical_or_high,
            findings=findings,
        )
    )
    output.metrics = {
        "split_name": split_name,
        "n_rows": n_rows,
        "n_cols": n_cols,
        "sampled_rows": len(sampled_df),
        "was_sampled": was_sampled,
        "duplicate_rows": dup_row_count,
        "duplicate_row_ratio": round(dup_row_ratio, 6),
        "duplicate_columns": [list(p) for p in dup_cols],
        "missing_counts": {str(k): int(v) for k, v in missing_counts.items() if v > 0},
        "missing_ratios": {str(k): round(float(v), 6) for k, v in missing_ratios.items() if v > 0},
        "constant_columns": constant_cols,
        "near_constant_columns": near_constant_cols,
        "infinite_value_columns": inf_cols,
        "numeric_as_string_columns": numeric_as_str_cols,
        "unique_counts": unique_counts,
        "numeric_summary": numeric_summary,
        "categorical_summary": categorical_summary,
        "class_distribution": class_distribution,
    }
    return output
