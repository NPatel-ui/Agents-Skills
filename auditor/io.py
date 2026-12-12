"""Read-only input loading, validation, hashing, and safe model-loading guards."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

import pandas as pd


class InputValidationError(ValueError):
    """Raised when user inputs fail upfront contract validation."""


class UnsafeModelLoadError(PermissionError):
    """Raised when attempting to unpickle a model file without --allow-unsafe-load."""


def compute_file_hash(path: str | Path) -> str:
    """Compute SHA-256 hex digest of a file without modifying it."""
    file_path = Path(path)
    hasher = hashlib.sha256()
    with file_path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def ensure_output_dir(output_dir: str | Path) -> Path:
    """Create the output directory if it does not exist and return its Path."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    return out


def load_dataframe(path: str | Path) -> pd.DataFrame:
    """Load a tabular dataset from CSV, Excel, or Parquet (read-only).

    Missing optional dependencies (openpyxl, pyarrow) raise clear ImportError messages.
    """
    file_path = Path(path)
    if not file_path.exists():
        raise InputValidationError(f"Data file not found: {file_path}")
    if not file_path.is_file():
        raise InputValidationError(f"Expected a file path, got directory or non-file: {file_path}")

    suffix = file_path.suffix.lower()
    if suffix == ".csv":
        try:
            df = pd.read_csv(file_path)
        except pd.errors.EmptyDataError as exc:
            raise InputValidationError(
                f"Dataset file '{file_path}' is empty or contains no columns to parse."
            ) from exc
        if df.empty:
            raise InputValidationError(
                f"Dataset file '{file_path}' contains 0 data rows."
            )
        return df
    if suffix in {".xlsx", ".xls"}:
        try:
            import openpyxl  # noqa: F401
        except ImportError as exc:
            raise ImportError(
                "Reading Excel files requires 'openpyxl'. Install it with: pip install ml-model-auditor[excel]"
            ) from exc
        return pd.read_excel(file_path)
    if suffix == ".parquet":
        try:
            import pyarrow  # noqa: F401
        except ImportError as exc:
            raise ImportError(
                "Reading Parquet files requires 'pyarrow'. Install it with: pip install ml-model-auditor[parquet]"
            ) from exc
        return pd.read_parquet(file_path)

    raise InputValidationError(
        f"Unsupported data file format '{suffix}' for {file_path}. Supported: .csv, .xlsx, .xls, .parquet."
    )


def load_predictions_csv(path: str | Path) -> pd.DataFrame:
    """Load and validate a predictions CSV file.

    Required columns: y_true, y_pred.
    Optional columns: y_proba, y_proba_<class>, split.
    """
    df = load_dataframe(path)
    required = {"y_true", "y_pred"}
    missing = required - set(df.columns)
    if missing:
        raise InputValidationError(
            f"Predictions file '{path}' is missing required column(s): {sorted(missing)}. "
            "Expected at least 'y_true' and 'y_pred' (plus optional 'y_proba' / 'y_proba_<class>' and 'split')."
        )
    if df.empty:
        raise InputValidationError(f"Predictions file '{path}' is empty.")
    return df


def load_model_file(path: str | Path, allow_unsafe_load: bool = False) -> Any:
    """Load a serialized sklearn model (.joblib/.pkl) ONLY when explicitly allowed.

    By default (allow_unsafe_load=False), refuses to load and explains that
    unpickling can execute arbitrary code, recommending the --predictions route.
    """
    if not allow_unsafe_load:
        raise UnsafeModelLoadError(
            f"Refusing to load serialized model file '{path}': unpickling (.pkl/.joblib) can execute "
            "arbitrary code. To audit model outputs safely without loading a pickle, export predictions "
            "to a CSV (y_true, y_pred, optional y_proba) and pass --predictions. If you trust this file "
            "and accept the risk, pass --allow-unsafe-load explicitly."
        )

    file_path = Path(path)
    if not file_path.exists():
        raise InputValidationError(f"Model file not found: {file_path}")

    suffix = file_path.suffix.lower()
    if suffix == ".joblib":
        import joblib

        return joblib.load(file_path)
    if suffix in {".pkl", ".pickle"}:
        import pickle

        with file_path.open("rb") as fh:
            return pickle.load(fh)

    raise InputValidationError(
        f"Unsupported model file extension '{suffix}' for {file_path}. Supported: .joblib, .pkl, .pickle."
    )


def split_single_dataset(
    df: pd.DataFrame,
    split_column: str,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split a single DataFrame into (train_df, test_df) using a split column."""
    if split_column not in df.columns:
        raise InputValidationError(f"Split column '{split_column}' not found in dataset columns.")

    normalized = df[split_column].astype(str).str.strip().str.lower()
    train_mask = normalized.isin({"train", "tr", "0"})
    test_mask = normalized.isin({"test", "te", "val", "validation", "1"})

    train_df = df.loc[train_mask].drop(columns=[split_column]).copy()
    test_df = df.loc[test_mask].drop(columns=[split_column]).copy()

    if train_df.empty or test_df.empty:
        unique_vals = sorted(df[split_column].dropna().unique().tolist())
        raise InputValidationError(
            f"Split column '{split_column}' did not yield non-empty train and test splits. "
            f"Found values: {unique_vals}. Expected values like 'train'/'test' (or 'val')."
        )
    return train_df, test_df
