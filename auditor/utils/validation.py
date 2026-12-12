"""Input validation, target inference, and task-type detection helpers."""

from __future__ import annotations

import pandas as pd

from auditor.io import InputValidationError

COMMON_TARGET_NAMES = ("target", "label", "y", "class", "outcome", "churn", "price")


def parse_id_columns(id_columns: str | list[str] | None) -> list[str]:
    """Parse comma-separated or list-based ID column specifications."""
    if id_columns is None:
        return []
    if isinstance(id_columns, str):
        return [col.strip() for col in id_columns.split(",") if col.strip()]
    return [str(col).strip() for col in id_columns if str(col).strip()]


def detect_target_column(
    df: pd.DataFrame,
    requested_target: str | None = None,
) -> tuple[str, bool]:
    """Resolve the target column name.

    Returns (target_column, was_inferred).
    Raises InputValidationError if the requested target is missing or cannot be inferred.
    """
    if requested_target is not None:
        if requested_target not in df.columns:
            raise InputValidationError(
                f"Target column '{requested_target}' not found. Available columns: {list(df.columns)}"
            )
        return requested_target, False

    lower_map = {str(col).lower(): str(col) for col in df.columns}
    for candidate in COMMON_TARGET_NAMES:
        if candidate in lower_map:
            return lower_map[candidate], True

    if len(df.columns) >= 2:
        return str(df.columns[-1]), True

    raise InputValidationError(
        "Could not infer target column automatically. Please specify --target explicitly."
    )


def detect_task_type(
    y: pd.Series,
    requested_task: str = "auto",
) -> tuple[str, bool]:
    """Detect whether the task is 'classification' or 'regression'.

    Returns (task_type, was_inferred).
    """
    normalized = requested_task.strip().lower()
    if normalized in {"classification", "regression"}:
        return normalized, False
    if normalized != "auto":
        raise InputValidationError(
            f"Invalid task '{requested_task}'. Expected 'classification', 'regression', or 'auto'."
        )

    clean = y.dropna()
    if clean.empty:
        raise InputValidationError("Target series is completely empty/null; cannot infer task type.")

    if pd.api.types.is_bool_dtype(clean) or pd.api.types.is_object_dtype(clean) or isinstance(
        clean.dtype, pd.CategoricalDtype
    ) or pd.api.types.is_string_dtype(clean):
        return "classification", True

    if pd.api.types.is_numeric_dtype(clean):
        nunique = clean.nunique()
        # Integer/low-cardinality heuristic: <= 20 unique values and all integer-valued
        if nunique <= 20 and (clean == clean.round()).all():
            return "classification", True
        return "regression", True

    return "classification", True
