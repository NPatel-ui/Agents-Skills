"""Deterministic sampling utilities for large datasets."""

from __future__ import annotations

import numpy as np
import pandas as pd


def deterministic_sample(
    df: pd.DataFrame,
    sample_size: int,
    target_col: str | None = None,
    seed: int = 42,
) -> tuple[pd.DataFrame, bool]:
    """Deterministically sample up to `sample_size` rows from a DataFrame.

    Uses stratified sampling when `target_col` is present and appears categorical/low-cardinality,
    falling back to uniform random sampling otherwise.

    Returns (sampled_df, was_sampled).
    """
    if len(df) <= sample_size:
        return df, False

    rng = np.random.default_rng(seed)
    if target_col and target_col in df.columns:
        target = df[target_col]
        nunique = target.nunique(dropna=True)
        if 2 <= nunique <= 50 and target.value_counts().min() >= 2:
            # Proportional stratified sampling
            frac = sample_size / len(df)
            sampled_parts = []
            for _, group in df.groupby(target_col, dropna=False, sort=True):
                n_take = max(1, int(round(len(group) * frac)))
                n_take = min(n_take, len(group))
                idx = rng.choice(group.index.to_numpy(), size=n_take, replace=False)
                sampled_parts.append(df.loc[idx])
            sampled = pd.concat(sampled_parts, axis=0)
            if len(sampled) > sample_size:
                keep_idx = rng.choice(sampled.index.to_numpy(), size=sample_size, replace=False)
                sampled = sampled.loc[keep_idx]
            return sampled.sort_index(), True

    chosen = rng.choice(df.index.to_numpy(), size=sample_size, replace=False)
    return df.loc[chosen].sort_index(), True
