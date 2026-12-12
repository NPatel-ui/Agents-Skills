"""Tests for auditor.io and auditor.utils."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from auditor.io import (
    InputValidationError,
    UnsafeModelLoadError,
    compute_file_hash,
    load_dataframe,
    load_model_file,
    load_predictions_csv,
    split_single_dataset,
)
from auditor.utils.sampling import deterministic_sample
from auditor.utils.validation import detect_target_column, detect_task_type


def test_refuses_model_load_without_flag(tmp_path: Path) -> None:
    model_path = tmp_path / "model.pkl"
    model_path.write_bytes(b"fake")
    with pytest.raises(UnsafeModelLoadError, match="--allow-unsafe-load"):
        load_model_file(model_path, allow_unsafe_load=False)


def test_load_csv_and_hash_unchanged(tmp_path: Path) -> None:
    csv_path = tmp_path / "data.csv"
    df = pd.DataFrame({"a": [1, 2, 3], "target": [0, 1, 0]})
    df.to_csv(csv_path, index=False)
    before_hash = compute_file_hash(csv_path)

    loaded = load_dataframe(csv_path)
    assert loaded.shape == (3, 2)
    assert compute_file_hash(csv_path) == before_hash


def test_load_predictions_validation(tmp_path: Path) -> None:
    bad_csv = tmp_path / "bad_preds.csv"
    pd.DataFrame({"y_true": [0, 1]}).to_csv(bad_csv, index=False)
    with pytest.raises(InputValidationError, match="missing required column"):
        load_predictions_csv(bad_csv)


def test_split_single_dataset() -> None:
    df = pd.DataFrame({"x": [1, 2, 3, 4], "split": ["train", "train", "test", "test"]})
    train_df, test_df = split_single_dataset(df, "split")
    assert len(train_df) == 2
    assert len(test_df) == 2
    assert "split" not in train_df.columns


def test_deterministic_sample_and_validation() -> None:
    df = pd.DataFrame({"x": range(200), "target": [0] * 150 + [1] * 50})
    s1, flag1 = deterministic_sample(df, 40, target_col="target", seed=42)
    s2, flag2 = deterministic_sample(df, 40, target_col="target", seed=42)
    assert flag1 is True and flag2 is True
    assert s1.equals(s2)
    assert len(s1) == 40

    target, inferred = detect_target_column(df, None)
    assert target == "target" and inferred is True
    task, task_inferred = detect_task_type(df["target"], "auto")
    assert task == "classification" and task_inferred is True
