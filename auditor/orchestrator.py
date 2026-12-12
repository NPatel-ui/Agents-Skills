"""Full audit orchestrator supporting DataFrames, CSV/Excel/Parquet, predictions CSV, and models."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, r2_score

from auditor.classification import audit_classification
from auditor.config import AuditConfig, load_config
from auditor.dataset import audit_dataset
from auditor.diagnostics import audit_overfitting
from auditor.explainability import audit_explainability
from auditor.io import (
    InputValidationError,
    ensure_output_dir,
    load_dataframe,
    load_model_file,
    load_predictions_csv,
    split_single_dataset,
)
from auditor.leakage import audit_leakage
from auditor.regression import audit_regression
from auditor.reporting import generate_reports
from auditor.robustness import audit_robustness
from auditor.schema import AuditResult, Category, CheckResult, Confidence, Finding, Severity
from auditor.training import audit_training
from auditor.utils.validation import detect_target_column, detect_task_type, parse_id_columns


def _extract_proba_from_predictions(pred_df: pd.DataFrame) -> np.ndarray | None:
    """Extract y_proba or y_proba_<class> columns from a predictions DataFrame."""
    if "y_proba" in pred_df.columns:
        return pred_df["y_proba"].to_numpy(dtype=float)
    proba_cols = sorted([c for c in pred_df.columns if str(c).startswith("y_proba_")])
    if proba_cols:
        return pred_df[proba_cols].to_numpy(dtype=float)
    return None


def _safe_run_module(
    audit_result: AuditResult,
    check_name: str,
    module_name: str,
    fn: Any,
) -> Any:
    """Run an audit module safely; record module failure as a failed CheckResult without crashing."""
    try:
        out = fn()
        audit_result.checks.extend(out.checks)
        audit_result.artifacts.extend(out.artifacts)
        audit_result.limitations.extend(out.limitations)
        return out
    except Exception as exc:
        audit_result.checks.append(
            CheckResult(
                check_name=check_name,
                executed=True,
                passed=False,
                findings=[
                    Finding(
                        id=f"{module_name.upper()}-ERR",
                        module=module_name,
                        title=f"Audit module '{module_name}' raised an unexpected error",
                        severity=Severity.HIGH,
                        confidence=Confidence.HIGH,
                        category=Category.MEASURED_FACT,
                        evidence={"error_type": type(exc).__name__, "error": str(exc)},
                        explanation=f"Module '{module_name}' failed during execution: {exc}",
                        recommendation="Inspect input shapes, column types, and model compatibility.",
                    )
                ],
            )
        )
        return None


def run_audit(
    train_df: pd.DataFrame | None = None,
    test_df: pd.DataFrame | None = None,
    data_df: pd.DataFrame | None = None,
    split_column: str | None = None,
    predictions_df: pd.DataFrame | None = None,
    model: Any = None,
    train_path: str | Path | None = None,
    test_path: str | Path | None = None,
    data_path: str | Path | None = None,
    predictions_path: str | Path | None = None,
    model_path: str | Path | None = None,
    allow_unsafe_load: bool = False,
    code_paths: list[str | Path] | None = None,
    target_col: str | None = None,
    task_type: str = "auto",
    time_column: str | None = None,
    group_column: str | None = None,
    id_columns: str | list[str] | None = None,
    positive_label: Any = None,
    config: AuditConfig | None = None,
    output_dir: str | Path | None = None,
    project_name: str = "ml-project",
) -> AuditResult:
    """Run the full ML Model Auditor pipeline on available inputs and write reports."""
    cfg = config or AuditConfig()
    out_dir = ensure_output_dir(output_dir or cfg.output_dir)
    parsed_ids = parse_id_columns(id_columns)

    # 1. Load file inputs if DataFrames/models were not passed directly
    if model is None and model_path is not None:
        model = load_model_file(model_path, allow_unsafe_load=allow_unsafe_load)

    if data_df is None and data_path is not None:
        data_df = load_dataframe(data_path)
    if data_df is not None and (train_df is None and test_df is None):
        if not split_column:
            train_df = data_df
        else:
            train_df, test_df = split_single_dataset(data_df, split_column)

    if train_df is None and train_path is not None:
        train_df = load_dataframe(train_path)
    if test_df is None and test_path is not None:
        test_df = load_dataframe(test_path)
    if predictions_df is None and predictions_path is not None:
        predictions_df = load_predictions_csv(predictions_path)

    if train_df is None and test_df is None and predictions_df is None and not code_paths:
        raise InputValidationError(
            "No audit inputs provided. Supply --train/--test, --data, --predictions, or --code."
        )

    # 2. Resolve target and task type
    ref_df = train_df if train_df is not None else test_df
    target_inferred = False
    task_inferred = False
    limitations: list[str] = []

    if ref_df is not None:
        target_col, target_inferred = detect_target_column(ref_df, target_col)
        resolved_task, task_inferred = detect_task_type(ref_df[target_col], task_type)
    elif predictions_df is not None:
        resolved_task, task_inferred = detect_task_type(predictions_df["y_true"], task_type)
    else:
        resolved_task = "classification" if task_type == "auto" else task_type
        task_inferred = task_type == "auto"

    if target_inferred:
        limitations.append(
            f"Target column '{target_col}' was inferred automatically (not explicitly specified via --target)."
        )
    if task_inferred:
        limitations.append(
            f"Task type '{resolved_task}' was inferred automatically (not explicitly specified via --task)."
        )

    result = AuditResult(
        project_info={
            "project_name": project_name,
            "task_type": resolved_task,
            "target_column": target_col,
            "time_column": time_column,
            "group_column": group_column,
            "id_columns": parsed_ids,
            "has_train_data": train_df is not None,
            "has_test_data": test_df is not None,
            "has_predictions": predictions_df is not None,
            "has_model": model is not None,
            "has_source_code": bool(code_paths),
        },
        config_used=cfg.to_dict(),
        limitations=limitations,
    )

    # 3. Dataset Audit
    is_imbalanced = False
    if ref_df is not None:
        ds_out = _safe_run_module(
            result,
            "dataset_quality",
            "dataset",
            lambda: audit_dataset(
                ref_df,
                config=cfg,
                target_col=target_col,
                task_type=resolved_task,
                output_dir=out_dir,
                split_name="train" if train_df is not None else "test",
            ),
        )
        if ds_out is not None:
            result.metrics["dataset"] = ds_out.metrics
            cd = ds_out.metrics.get("class_distribution", {})
            if cd and cd.get("imbalance_ratio", 1.0) >= cfg.imbalance_warn_ratio:
                is_imbalanced = True
        if train_df is not None and test_df is not None:
            ds_test_out = _safe_run_module(
                result,
                "dataset_quality_test",
                "dataset",
                lambda: audit_dataset(
                    test_df,
                    config=cfg,
                    target_col=target_col,
                    task_type=resolved_task,
                    output_dir=out_dir,
                    split_name="test",
                ),
            )
            if ds_test_out is not None:
                result.metrics["dataset_test"] = ds_test_out.metrics
    else:
        result.checks.append(
            CheckResult(
                check_name="dataset_quality",
                executed=False,
                passed=None,
                skipped_reason="No dataset (--train/--test/--data) provided.",
            )
        )

    # 4. Leakage Audit
    if train_df is not None or code_paths:
        leak_out = _safe_run_module(
            result,
            "leakage_detection",
            "leakage",
            lambda: audit_leakage(
                train_df=train_df,
                test_df=test_df,
                target_col=target_col,
                task_type=resolved_task,
                id_columns=parsed_ids,
                group_column=group_column,
                time_column=time_column,
                source_paths=code_paths,
                config=cfg,
            ),
        )
        if leak_out is not None:
            result.metrics["leakage"] = leak_out.metrics
    else:
        result.checks.append(
            CheckResult(
                check_name="leakage_detection",
                executed=False,
                passed=None,
                skipped_reason="Neither dataset nor Python source code provided.",
            )
        )

    # 5. Training Process Audit
    train_proc_out = _safe_run_module(
        result,
        "training_process",
        "training",
        lambda: audit_training(
            source_paths=code_paths,
            has_time_column=bool(time_column),
            is_imbalanced=is_imbalanced,
            config=cfg,
        ),
    )
    if train_proc_out is not None and train_proc_out.metrics:
        result.metrics["training"] = train_proc_out.metrics

    # 6. Model Performance (from predictions_df or model + test_df)
    y_true_eval: np.ndarray | None = None
    y_pred_eval: np.ndarray | None = None
    y_proba_eval: np.ndarray | None = None
    y_train_ref = train_df[target_col].to_numpy() if (train_df is not None and target_col in train_df.columns) else None
    n_features: int | None = None

    if predictions_df is not None:
        eval_df = predictions_df
        if "split" in predictions_df.columns:
            test_rows = predictions_df[
                predictions_df["split"].astype(str).str.lower().isin({"test", "val", "validation", "te"})
            ]
            if not test_rows.empty:
                eval_df = test_rows
        y_true_eval = eval_df["y_true"].to_numpy()
        y_pred_eval = eval_df["y_pred"].to_numpy()
        y_proba_eval = _extract_proba_from_predictions(eval_df)
    elif model is not None and test_df is not None and target_col in test_df.columns:
        if hasattr(model, "feature_names_in_") and all(c in test_df.columns for c in model.feature_names_in_):
            X_test_eval = test_df[list(model.feature_names_in_)]
        else:
            X_test_eval = test_df.drop(columns=[target_col])
        n_features = X_test_eval.shape[1]
        y_true_eval = test_df[target_col].to_numpy()
        y_pred_eval = np.asarray(model.predict(X_test_eval))
        if resolved_task == "classification" and hasattr(model, "predict_proba"):
            try:
                y_proba_eval = model.predict_proba(X_test_eval)
            except Exception:
                y_proba_eval = None

    baseline_score: float | None = None
    val_score: float | None = None
    if y_true_eval is not None and y_pred_eval is not None:
        if resolved_task == "classification":
            clf_out = _safe_run_module(
                result,
                "classification_performance",
                "classification",
                lambda: audit_classification(
                    y_true=y_true_eval,
                    y_pred=y_pred_eval,
                    y_proba=y_proba_eval,
                    positive_label=positive_label,
                    y_train=y_train_ref,
                    config=cfg,
                    output_dir=out_dir,
                    split_name="test",
                ),
            )
            if clf_out is not None:
                result.metrics["classification"] = clf_out.metrics
                val_score = clf_out.metrics.get("macro_f1")
                baseline_score = clf_out.metrics.get("dummy_baseline", {}).get("macro_f1")
        else:
            if n_features is None and ref_df is not None and target_col in ref_df.columns:
                n_features = ref_df.shape[1] - 1
            reg_out = _safe_run_module(
                result,
                "regression_performance",
                "regression",
                lambda: audit_regression(
                    y_true=y_true_eval,
                    y_pred=y_pred_eval,
                    n_features=n_features,
                    y_train=y_train_ref,
                    config=cfg,
                    output_dir=out_dir,
                    split_name="test",
                ),
            )
            if reg_out is not None:
                result.metrics["regression"] = reg_out.metrics
                val_score = reg_out.metrics.get("r2")
                baseline_score = 0.0
    else:
        result.checks.append(
            CheckResult(
                check_name="model_performance",
                executed=False,
                passed=None,
                skipped_reason="Neither --predictions nor (fitted model + --test) were provided.",
            )
        )

    # 7. Overfitting / Underfitting Diagnostics
    def _model_features(df_in: pd.DataFrame | None) -> pd.DataFrame | None:
        if df_in is None:
            return None
        if model is not None and hasattr(model, "feature_names_in_") and all(c in df_in.columns for c in model.feature_names_in_):
            return df_in[list(model.feature_names_in_)]
        return df_in.drop(columns=[target_col]) if target_col in df_in.columns else df_in

    X_train_m = _model_features(train_df)
    y_train_m = train_df[target_col] if (train_df is not None and target_col in train_df.columns) else None
    X_test_m = _model_features(test_df)
    y_test_m = test_df[target_col] if (test_df is not None and target_col in test_df.columns) else None

    train_score: float | None = None
    if model is not None and X_train_m is not None and y_train_m is not None:
        tr_pred = model.predict(X_train_m)
        if resolved_task == "classification":
            train_score = float(f1_score(y_train_m, tr_pred, average="macro", zero_division=0))
        else:
            train_score = float(r2_score(y_train_m, tr_pred))
    elif predictions_df is not None and "split" in predictions_df.columns:
        tr_rows = predictions_df[predictions_df["split"].astype(str).str.lower().isin({"train", "tr"})]
        if not tr_rows.empty:
            if resolved_task == "classification":
                train_score = float(f1_score(tr_rows["y_true"], tr_rows["y_pred"], average="macro", zero_division=0))
            else:
                train_score = float(r2_score(tr_rows["y_true"], tr_rows["y_pred"]))

    if train_score is not None and val_score is not None:
        diag_n_features = X_train_m.shape[1] if X_train_m is not None else None
        diag_out = _safe_run_module(
            result,
            "overfitting_diagnostics",
            "diagnostics",
            lambda: audit_overfitting(
                train_score=train_score,
                val_score=val_score,
                baseline_score=baseline_score,
                metric_name="macro_f1" if resolved_task == "classification" else "r2",
                model=model,
                X_train=X_train_m,
                y_train=y_train_m,
                X_test=X_test_m,
                y_test=y_test_m,
                n_features=diag_n_features,
                task_type=resolved_task,
                config=cfg,
                output_dir=out_dir,
            ),
        )
        if diag_out is not None:
            result.metrics["diagnostics"] = diag_out.metrics
    else:
        result.checks.append(
            CheckResult(
                check_name="overfitting_diagnostics",
                executed=False,
                passed=None,
                skipped_reason="Requires both train and test/validation scores (via fitted model + splits or predictions with split column).",
            )
        )

    # 8. Explainability & 9. Robustness (require fitted model + evaluation features)
    X_eval = X_test_m if X_test_m is not None else X_train_m
    y_eval = y_test_m if y_test_m is not None else y_train_m

    if model is not None and X_eval is not None and y_eval is not None:
        exp_out = _safe_run_module(
            result,
            "explainability_audit",
            "explainability",
            lambda: audit_explainability(
                model=model,
                X=X_eval,
                y=y_eval,
                config=cfg,
                output_dir=out_dir,
            ),
        )
        if exp_out is not None:
            result.metrics["explainability"] = exp_out.metrics

        rob_out = _safe_run_module(
            result,
            "robustness_reliability",
            "robustness",
            lambda: audit_robustness(
                model=model,
                X=X_eval,
                task_type=resolved_task,
                config=cfg,
            ),
        )
        if rob_out is not None:
            result.metrics["robustness"] = rob_out.metrics
    else:
        result.checks.append(
            CheckResult(
                check_name="explainability_audit",
                executed=False,
                passed=None,
                skipped_reason="Fitted model and feature matrix X/y not provided.",
            )
        )
        result.checks.append(
            CheckResult(
                check_name="robustness_reliability",
                executed=False,
                passed=None,
                skipped_reason="Fitted model and feature matrix X not provided.",
            )
        )

    # 10. Generate Markdown + JSON reports
    generate_reports(result, output_dir=out_dir)
    return result


def build_arg_parser() -> argparse.ArgumentParser:
    """Build CLI argument parser for the full audit orchestrator."""
    parser = argparse.ArgumentParser(description="Run full ML Model Auditor pipeline.")
    parser.add_argument("--train", help="Path to training dataset (.csv, .xlsx, .parquet)")
    parser.add_argument("--test", help="Path to test/validation dataset (.csv, .xlsx, .parquet)")
    parser.add_argument("--data", help="Path to single dataset (optionally with --split-column)")
    parser.add_argument("--split-column", help="Column name indicating train/test split in --data")
    parser.add_argument("--predictions", help="Path to predictions CSV (y_true, y_pred, optional y_proba)")
    parser.add_argument("--model", help="Path to serialized model (.joblib/.pkl); requires --allow-unsafe-load")
    parser.add_argument(
        "--allow-unsafe-load",
        action="store_true",
        help="Explicitly allow unpickling a model file (security risk on untrusted files).",
    )
    parser.add_argument("--code", nargs="*", help="Python training script(s) for static AST analysis")
    parser.add_argument("--target", help="Target column name")
    parser.add_argument("--task", default="auto", choices=["auto", "classification", "regression"])
    parser.add_argument("--time-column", help="Timestamp column for temporal leakage checks")
    parser.add_argument("--group-column", help="Group column for group overlap leakage checks")
    parser.add_argument("--id-columns", help="Comma-separated ID column names")
    parser.add_argument("--positive-label", help="Positive class label for binary classification")
    parser.add_argument("--output-dir", default="./audit_output", help="Output directory for reports and plots")
    parser.add_argument("--sample-size", type=int, help="Max rows for expensive profiling checks")
    parser.add_argument("--seed", type=int, help="Random seed for reproducibility")
    parser.add_argument("--config", help="Path to YAML/JSON config file")
    parser.add_argument("--project-name", default="ml-project", help="Project name for report header")
    parser.add_argument("--debug", action="store_true", help="Show full Python traceback on errors")
    return parser


def main(argv: list[str] | None = None) -> int:
    """CLI entry point for ml-audit / run_audit.py."""
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    try:
        cfg = load_config(
            args.config,
            overrides={
                "sample_size": args.sample_size,
                "seed": args.seed,
                "output_dir": args.output_dir,
            },
        )
        result = run_audit(
            train_path=args.train,
            test_path=args.test,
            data_path=args.data,
            split_column=args.split_column,
            predictions_path=args.predictions,
            model_path=args.model,
            allow_unsafe_load=args.allow_unsafe_load,
            code_paths=args.code,
            target_col=args.target,
            task_type=args.task,
            time_column=args.time_column,
            group_column=args.group_column,
            id_columns=args.id_columns,
            positive_label=args.positive_label,
            config=cfg,
            output_dir=args.output_dir,
            project_name=args.project_name,
        )
    except Exception as exc:
        if args.debug:
            raise
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    print(result.to_json())
    return 0


if __name__ == "__main__":
    sys.exit(main())
