"""Shared pytest fixtures for ML Model Auditor tests."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest


@pytest.fixture
def seed() -> int:
    """Deterministic seed for all tests."""
    return 42


@pytest.fixture
def dirty_dataset(seed: int) -> pd.DataFrame:
    """Synthetic dataset with missing values, duplicates, constant cols, inf, and imbalance."""
    rng = np.random.default_rng(seed)
    n = 120
    df = pd.DataFrame(
        {
            "id": np.arange(n),
            "num_clean": rng.normal(10.0, 2.0, size=n),
            "num_missing": np.where(rng.random(n) < 0.35, np.nan, rng.normal(0, 1, size=n)),
            "num_inf": np.where(np.arange(n) == 5, np.inf, rng.normal(5, 1, size=n)),
            "num_as_str": [str(round(v, 2)) for v in rng.normal(50, 5, size=n)],
            "const_col": np.ones(n),
            "near_const": np.where(np.arange(n) == 10, 99, 1),
            "dup_col_a": np.arange(n) * 2,
            "dup_col_b": np.arange(n) * 2,
            "target": np.where(np.arange(n) < 7, 1, 0),  # 113:10 after dups -> >11:1 imbalance
        }
    )
    # Add exact duplicate rows
    df = pd.concat([df, df.iloc[[0, 1, 2]]], ignore_index=True)
    return df
