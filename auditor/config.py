"""Centralized configuration and documented default thresholds for auditing."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Any

import yaml


@dataclass
class AuditConfig:
    """Configuration and thresholds for all audit modules.

    Every threshold used by the auditing engine lives here so there are no
    hidden magic numbers. Any field can be overridden via YAML/JSON config
    or CLI arguments.
    """

    # Dataset quality thresholds
    missing_warn_ratio: float = 0.05
    missing_high_ratio: float = 0.30
    imbalance_warn_ratio: float = 3.0
    imbalance_high_ratio: float = 10.0
    near_constant_ratio: float = 0.99
    outlier_method: str = "iqr"
    outlier_iqr_k: float = 1.5
    outlier_zscore_threshold: float = 3.0
    outlier_warn_ratio: float = 0.05
    duplicate_row_high_ratio: float = 0.05
    numeric_string_parse_fraction: float = 0.90

    # Leakage detection thresholds
    leakage_corr_medium: float = 0.80
    leakage_corr_high: float = 0.95
    leakage_mi_threshold: float = 0.50
    leakage_single_feature_score: float = 0.95
    # Score at/above which a single feature alone predicts the target almost perfectly
    # (corroborating evidence that lifts an association finding from MEDIUM to HIGH).
    leakage_deterministic_score: float = 0.99
    # Cross-split row matches are CONFIRMED duplicates only when the compared columns identify
    # training rows (at least this fraction of train rows is unique); otherwise they are POTENTIAL collisions.
    dup_confirm_min_unique_ratio: float = 0.99
    dup_collision_medium_ratio: float = 0.05
    # Severity of CONFIRMED duplicates scales with the share of test rows affected.
    dup_critical_ratio: float = 0.10
    dup_high_ratio: float = 0.03

    # Overfitting, CV stability, and baseline thresholds
    overfit_gap_cv_std_multiplier: float = 2.0
    overfit_min_gap: float = 0.03
    baseline_min_lift: float = 0.05
    fold_variance_threshold: float = 0.05

    # Classification & calibration thresholds
    calibration_bins: int = 10
    ece_warn_threshold: float = 0.10
    threshold_f1_gain_min: float = 0.05
    suspicious_perfect_score_threshold: float = 0.995
    near_zero_recall_threshold: float = 0.05
    min_samples_per_feature: int = 20

    # Regression diagnostic thresholds
    heteroscedasticity_corr_threshold: float = 0.30
    heteroscedasticity_pvalue_threshold: float = 0.05
    residual_bias_std_ratio: float = 0.10
    influential_residual_z: float = 3.5

    # Explainability & robustness thresholds
    dominant_feature_importance_threshold: float = 0.50
    permutation_repeats: int = 5
    noise_perturbation_scale: float = 0.01
    noise_sensitivity_threshold: float = 0.10

    # Execution & reproducibility settings
    sample_size: int = 50000
    seed: int = 42
    output_dir: str = "./audit_output"

    def __post_init__(self) -> None:
        if self.outlier_method not in {"iqr", "zscore"}:
            raise ValueError(f"outlier_method must be 'iqr' or 'zscore', got '{self.outlier_method}'.")
        if not 0.0 <= self.missing_warn_ratio <= self.missing_high_ratio <= 1.0:
            raise ValueError("missing_warn_ratio and missing_high_ratio must satisfy 0 <= warn <= high <= 1.")
        if not 0.0 <= self.leakage_corr_medium <= self.leakage_corr_high <= 1.0:
            raise ValueError("leakage_corr_medium and leakage_corr_high must satisfy 0 <= medium <= high <= 1.")
        if self.sample_size <= 0:
            raise ValueError("sample_size must be positive.")
        if self.calibration_bins < 2:
            raise ValueError("calibration_bins must be at least 2.")

    def to_dict(self) -> dict[str, Any]:
        """Return configuration as a plain dictionary."""
        return asdict(self)


def load_config(
    config_path: str | Path | None = None,
    overrides: dict[str, Any] | None = None,
) -> AuditConfig:
    """Load AuditConfig from an optional YAML/JSON file and apply overrides."""
    values: dict[str, Any] = {}
    valid_keys = {f.name for f in fields(AuditConfig)}

    if config_path is not None:
        path = Path(config_path)
        if not path.exists():
            raise FileNotFoundError(f"Config file not found: {path}")
        raw_text = path.read_text(encoding="utf-8")
        if path.suffix.lower() in {".yaml", ".yml"}:
            loaded = yaml.safe_load(raw_text) or {}
        elif path.suffix.lower() == ".json":
            loaded = json.loads(raw_text)
        else:
            raise ValueError(f"Unsupported config format '{path.suffix}'. Use .yaml, .yml, or .json.")

        if not isinstance(loaded, dict):
            raise ValueError(f"Config file '{path}' must contain a mapping/object at the top level.")
        for k, v in loaded.items():
            if k in valid_keys:
                values[k] = v

    if overrides:
        for k, v in overrides.items():
            if v is not None and k in valid_keys:
                values[k] = v

    return AuditConfig(**values)
