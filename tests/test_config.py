"""Tests for auditor.config."""

from __future__ import annotations

from pathlib import Path

import pytest

from auditor.config import AuditConfig, load_config


def test_default_config_valid() -> None:
    cfg = AuditConfig()
    assert cfg.missing_warn_ratio == 0.05
    assert cfg.leakage_corr_high == 0.95
    assert cfg.outlier_method == "iqr"


def test_load_config_yaml_and_overrides(tmp_path: Path) -> None:
    cfg_file = tmp_path / "audit.yaml"
    cfg_file.write_text("missing_warn_ratio: 0.10\nseed: 123\n", encoding="utf-8")

    cfg = load_config(cfg_file, overrides={"seed": 999, "sample_size": None})
    assert cfg.missing_warn_ratio == 0.10
    assert cfg.seed == 999
    assert cfg.sample_size == 50000


def test_invalid_config_raises() -> None:
    with pytest.raises(ValueError, match="outlier_method"):
        AuditConfig(outlier_method="mad")
