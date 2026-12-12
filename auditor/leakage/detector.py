"""Data leakage detector combining statistical checks, split overlap, and AST static analysis."""

from __future__ import annotations

import ast
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.feature_selection import mutual_info_classif, mutual_info_regression
from sklearn.metrics import r2_score, roc_auc_score
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

from auditor.config import AuditConfig
from auditor.schema import Category, CheckResult, Confidence, Finding, LeakageStatus, Severity
from auditor.utils.sampling import deterministic_sample

SUSPICIOUS_NAME_TOKENS = (
    "leak",
    "target",
    "label",
    "outcome",
    "future",
    "post_",
    "after_",
    "churned",
    "ground_truth",
)

PREPROCESSING_CALLS = {
    "StandardScaler",
    "MinMaxScaler",
    "RobustScaler",
    "MaxAbsScaler",
    "SimpleImputer",
    "KNNImputer",
    "IterativeImputer",
    "OneHotEncoder",
    "OrdinalEncoder",
    "LabelEncoder",
    "TargetEncoder",
    "SelectKBest",
    "SelectFromModel",
    "PCA",
    "TfidfVectorizer",
    "CountVectorizer",
}


@dataclass
class LeakageAuditOutput:
    """Structured output from the leakage detector."""

    checks: list[CheckResult] = field(default_factory=list)
    metrics: dict[str, Any] = field(default_factory=dict)
    artifacts: list[str] = field(default_factory=list)
    limitations: list[str] = field(default_factory=list)


def _get_call_name(node: ast.Call) -> str:
    """Extract the simple function or method name from an ast.Call node."""
    if isinstance(node.func, ast.Name):
        return node.func.id
    if isinstance(node.func, ast.Attribute):
        return node.func.attr
    return ""


def _get_root_name(node: ast.AST) -> str | None:
    """Extract the root variable name from an AST expression."""
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Subscript):
        return _get_root_name(node.value)
    if isinstance(node, ast.Attribute):
        return _get_root_name(node.value)
    return None


def analyze_code_leakage(source_code: str, file_label: str = "<source>") -> list[Finding]:
    """Statically analyze Python source code with `ast` for preprocessing/tuning leakage.

    Never executes the analyzed code.
    """
    findings: list[Finding] = []
    try:
        tree = ast.parse(source_code)
    except SyntaxError as exc:
        findings.append(
            Finding(
                id="LEAK-AST-ERR",
                module="leakage",
                title="Could not parse Python source for leakage AST analysis",
                severity=Severity.INFORMATIONAL,
                confidence=Confidence.LOW,
                category=Category.UNVERIFIED_ASSUMPTION,
                evidence={"file": file_label, "error": str(exc)},
                explanation="SyntaxError prevented static AST analysis of the training script.",
                recommendation="Verify preprocessing and splitting order manually.",
            )
        )
        return findings

    split_lines: list[int] = []
    split_input_vars: set[str] = set()
    test_vars: set[str] = set()
    preproc_instances: set[str] = set()

    # First pass: locate train_test_split calls and preprocessing instantiations
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign):
            if isinstance(node.value, ast.Call):
                cname = _get_call_name(node.value)
                if cname in PREPROCESSING_CALLS:
                    for tgt in node.targets:
                        if isinstance(tgt, ast.Name):
                            preproc_instances.add(tgt.id)
                if cname == "train_test_split":
                    split_lines.append(node.lineno)
                    for arg in node.value.args:
                        rname = _get_root_name(arg)
                        if rname:
                            split_input_vars.add(rname)
                    for tgt in node.targets:
                        if isinstance(tgt, ast.Tuple):
                            for elt in tgt.elts:
                                if isinstance(elt, ast.Name) and "test" in elt.id.lower():
                                    test_vars.add(elt.id)
        elif isinstance(node, ast.Call) and _get_call_name(node) == "train_test_split":
            split_lines.append(node.lineno)
            for arg in node.args:
                rname = _get_root_name(arg)
                if rname:
                    split_input_vars.add(rname)

    first_split_line = min(split_lines) if split_lines else None
    # Second pass: detect fit / fit_transform before train_test_split, and tuning on test_vars
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        cname = _get_call_name(node)
        lineno = getattr(node, "lineno", 0)

        if cname in {"fit", "fit_transform"} and isinstance(node.func, ast.Attribute):
            caller = _get_root_name(node.func.value)
            arg_vars = {_get_root_name(a) for a in node.args if _get_root_name(a)}
            if first_split_line is not None and lineno < first_split_line:
                if (caller in preproc_instances) or bool(arg_vars & split_input_vars):
                    findings.append(
                        Finding(
                            id="LEAK-AST-FIT-BEFORE-SPLIT",
                            module="leakage",
                            title="Preprocessing fit/fit_transform called before train_test_split",
                            severity=Severity.CRITICAL,
                            confidence=Confidence.HIGH,
                            category=Category.MEASURED_FACT,
                            status=LeakageStatus.CONFIRMED,
                            evidence={
                                "file": file_label,
                                "line": lineno,
                                "split_line": first_split_line,
                                "call": f"{caller}.{cname}" if caller else cname,
                                "arguments": sorted(arg_vars),
                            },
                            explanation=(
                                f"`{cname}` is called at line {lineno} before `train_test_split` at line "
                                f"{first_split_line}. Fitting scalers, imputers, encoders, or selectors on the "
                                "full dataset leaks test-set distribution statistics into training."
                            ),
                            recommendation=(
                                "Move preprocessing inside a scikit-learn Pipeline/ColumnTransformer and fit only "
                                "on training folds."
                            ),
                        )
                    )

        if cname in {"GridSearchCV", "RandomizedSearchCV", "cross_val_score"}:
            # Check if test variable is passed directly
            for arg in node.args:
                rname = _get_root_name(arg)
                if rname and rname in test_vars:
                    findings.append(
                        Finding(
                            id="LEAK-AST-TUNE-ON-TEST",
                            module="leakage",
                            title="Hyperparameter tuning or CV run on test split",
                            severity=Severity.CRITICAL,
                            confidence=Confidence.HIGH,
                            category=Category.MEASURED_FACT,
                            status=LeakageStatus.CONFIRMED,
                            evidence={
                                "file": file_label,
                                "line": lineno,
                                "call": cname,
                                "test_variable": rname,
                            },
                            explanation=f"`{cname}` at line {lineno} references test variable `{rname}`.",
                            recommendation="Run hyperparameter search strictly on training/validation folds; keep the test set untouched until final evaluation.",
                        )
                    )

    return findings


def _correlation_ratio(x: np.ndarray, classes: np.ndarray) -> float:
    """Correlation ratio (eta) between a numeric feature and categorical class labels, in [0, 1]."""
    overall = float(np.mean(x))
    sst = float(np.sum((x - overall) ** 2))
    if sst <= 0:
        return 0.0
    ssb = 0.0
    for cls in np.unique(classes):
        grp = x[classes == cls]
        ssb += len(grp) * (float(np.mean(grp)) - overall) ** 2
    return float(np.sqrt(ssb / sst))


def audit_leakage(
    train_df: pd.DataFrame | None = None,
    test_df: pd.DataFrame | None = None,
    target_col: str | None = None,
    task_type: str = "classification",
    id_columns: list[str] | None = None,
    group_column: str | None = None,
    time_column: str | None = None,
    source_paths: list[str | Path] | None = None,
    config: AuditConfig | None = None,
) -> LeakageAuditOutput:
    """Run tabular, split-overlap, temporal, group, and AST leakage checks."""
    cfg = config or AuditConfig()
    output = LeakageAuditOutput()
    findings: list[Finding] = []
    if train_df is None and not source_paths:
        output.checks.append(
            CheckResult(
                check_name="leakage_detection",
                executed=False,
                passed=None,
                skipped_reason="Neither dataset nor Python source files were provided for leakage detection.",
            )
        )
        return output

    metrics: dict[str, Any] = {}

    if train_df is not None:
        sampled_train, _ = deterministic_sample(train_df, cfg.sample_size, target_col=target_col, seed=cfg.seed)
        feature_cols = [c for c in train_df.columns if c != target_col]

        # 1. Target-related column names (POTENTIAL)
        suspicious_name_cols = []
        target_lower = target_col.lower() if target_col else ""
        for col in feature_cols:
            cl = str(col).lower()
            if any(tok in cl for tok in SUSPICIOUS_NAME_TOKENS) or (target_lower and target_lower in cl):
                suspicious_name_cols.append(str(col))
        if suspicious_name_cols:
            findings.append(
                Finding(
                    id="LEAK-NAME-SUSPICIOUS",
                    module="leakage",
                    title="Feature names suggest potential target or future leakage",
                    severity=Severity.MEDIUM,
                    confidence=Confidence.LOW,
                    category=Category.SUSPECTED_PROBLEM,
                    status=LeakageStatus.POTENTIAL,
                    evidence={"columns": suspicious_name_cols, "target_col": target_col},
                    explanation=(
                        "Column name(s) contain target-related or post-outcome tokens. Name alone does not "
                        "confirm leakage; verify collection timing relative to prediction time."
                    ),
                    recommendation="Confirm with domain owners that these features are available at inference time.",
                )
            )

        # 2. Train-Test overlap checks (CONFIRMED when exact overlap exists)
        if test_df is not None and not test_df.empty:
            shared_feats = [c for c in feature_cols if c in test_df.columns]
            if shared_feats:
                tr_row_hash = pd.util.hash_pandas_object(train_df[shared_feats], index=False)
                te_row_hash = pd.util.hash_pandas_object(test_df[shared_feats], index=False)
                match_mask = te_row_hash.isin(set(tr_row_hash.tolist()))
                dup_overlap = int(match_mask.sum())
                # Fraction of train rows that are unique on the compared columns. When the compared
                # columns identify rows (ratio ~ 1), a cross-split match is a duplicated record; when many
                # train rows already repeat internally, matches can be coincidental feature collisions.
                train_unique_ratio = float(tr_row_hash.nunique() / max(len(tr_row_hash), 1))
                metrics["train_test_duplicate_rows"] = dup_overlap
                metrics["train_unique_row_ratio"] = round(train_unique_ratio, 4)
                if dup_overlap > 0:
                    label_agreement = None
                    if target_col and target_col in train_df.columns and target_col in test_df.columns:
                        train_labels = pd.Series(train_df[target_col].to_numpy(), index=tr_row_hash.to_numpy())
                        first_label = train_labels[~train_labels.index.duplicated()]
                        matched_hashes = te_row_hash[match_mask].to_numpy()
                        test_side = test_df.loc[match_mask.to_numpy(), target_col].to_numpy()
                        train_side = first_label.reindex(matched_hashes).to_numpy()
                        label_agreement = round(float(np.mean(train_side == test_side)), 4)
                    overlap_ratio = round(dup_overlap / len(test_df), 6)
                    dup_evidence = {
                        "overlapping_test_rows": dup_overlap,
                        "test_rows": len(test_df),
                        "overlap_ratio": overlap_ratio,
                        "features_compared": len(shared_feats),
                        "train_unique_row_ratio": round(train_unique_ratio, 4),
                        "label_agreement_among_matches": label_agreement,
                    }
                    if train_unique_ratio >= cfg.dup_confirm_min_unique_ratio:
                        findings.append(
                            Finding(
                                id="LEAK-DUP-ROWS",
                                module="leakage",
                                title="Exact duplicate feature rows shared between train and test",
                                # The duplication is a confirmed fact; severity scales with how much of the
                                # test set it can inflate (one repeated row in Iris is not a CRITICAL defect).
                                severity=(
                                    Severity.CRITICAL
                                    if overlap_ratio >= cfg.dup_critical_ratio
                                    else Severity.HIGH
                                    if overlap_ratio >= cfg.dup_high_ratio
                                    else Severity.MEDIUM
                                ),
                                confidence=Confidence.HIGH,
                                category=Category.MEASURED_FACT,
                                status=LeakageStatus.CONFIRMED,
                                evidence=dup_evidence,
                                explanation=(
                                    f"{dup_overlap} test rows have identical feature vectors in the training set. "
                                    "The compared columns uniquely identify training rows, so these are duplicated "
                                    "records, which inflate test metrics through memorization."
                                ),
                                recommendation="Deduplicate records before splitting into train and test sets.",
                            )
                        )
                    else:
                        findings.append(
                            Finding(
                                id="LEAK-DUP-COLLISION",
                                module="leakage",
                                title="Train and test rows share identical feature values (may be coincidental)",
                                severity=Severity.MEDIUM if overlap_ratio >= cfg.dup_collision_medium_ratio else Severity.LOW,
                                confidence=Confidence.LOW,
                                category=Category.SUSPECTED_PROBLEM,
                                status=LeakageStatus.POTENTIAL,
                                evidence=dup_evidence,
                                explanation=(
                                    f"{dup_overlap} test rows match a training row on all {len(shared_feats)} compared "
                                    "feature columns, but many training rows already repeat on these columns "
                                    f"(only {train_unique_ratio:.1%} are unique). With few or low-cardinality features, "
                                    "different records can legitimately share identical values, so this is not "
                                    "proof of duplicated records."
                                ),
                                recommendation=(
                                    "Check whether a unique record identifier (or columns you dropped, such as names or "
                                    "ticket numbers) shows these are the same entities. If they are different entities, "
                                    "no action is needed."
                                ),
                                limitations=(
                                    "Identifier columns removed before the audit cannot be compared; pass them via "
                                    "--id-columns to confirm or rule out duplicated records."
                                ),
                            )
                        )

            # ID overlap
            for id_col in id_columns or []:
                if id_col in train_df.columns and id_col in test_df.columns:
                    tr_ids = set(train_df[id_col].dropna().tolist())
                    te_ids = set(test_df[id_col].dropna().tolist())
                    overlap_ids = tr_ids & te_ids
                    if overlap_ids:
                        findings.append(
                            Finding(
                                id=f"LEAK-ID-OVERLAP-{id_col}",
                                module="leakage",
                                title=f"ID overlap across train and test in '{id_col}'",
                                severity=Severity.CRITICAL,
                                confidence=Confidence.HIGH,
                                category=Category.MEASURED_FACT,
                                status=LeakageStatus.CONFIRMED,
                                evidence={
                                    "id_column": id_col,
                                    "overlapping_id_count": len(overlap_ids),
                                },
                                explanation=f"{len(overlap_ids)} unique IDs in '{id_col}' appear in both train and test.",
                                recommendation="Split by entity/ID so the same entity never appears in both splits.",
                            )
                        )

            # Group overlap
            if group_column and group_column in train_df.columns and group_column in test_df.columns:
                tr_grp = set(train_df[group_column].dropna().tolist())
                te_grp = set(test_df[group_column].dropna().tolist())
                grp_overlap = tr_grp & te_grp
                metrics["group_overlap_count"] = len(grp_overlap)
                if grp_overlap:
                    findings.append(
                        Finding(
                            id="LEAK-GROUP-OVERLAP",
                            module="leakage",
                            title=f"Group overlap across train and test in '{group_column}'",
                            severity=Severity.CRITICAL,
                            confidence=Confidence.HIGH,
                            category=Category.MEASURED_FACT,
                            status=LeakageStatus.CONFIRMED,
                            evidence={
                                "group_column": group_column,
                                "overlapping_groups": len(grp_overlap),
                            },
                            explanation=(
                                f"{len(grp_overlap)} group(s) in '{group_column}' appear in both train and test, "
                                "violating group independence."
                            ),
                            recommendation="Use GroupShuffleSplit or GroupKFold on the group column.",
                        )
                    )

            # Temporal leakage
            if time_column and time_column in train_df.columns and time_column in test_df.columns:
                tr_time = pd.to_datetime(train_df[time_column], errors="coerce").dropna()
                te_time = pd.to_datetime(test_df[time_column], errors="coerce").dropna()
                if not tr_time.empty and not te_time.empty:
                    tr_max = tr_time.max()
                    te_min = te_time.min()
                    out_of_order = int((te_time < tr_max).sum())
                    metrics["temporal_overlap_count"] = out_of_order
                    if out_of_order > 0:
                        findings.append(
                            Finding(
                                id="LEAK-TEMPORAL-OVERLAP",
                                module="leakage",
                                title="Temporal split overlap: train and test date ranges interleave",
                                severity=Severity.HIGH,
                                confidence=Confidence.HIGH,
                                category=Category.MEASURED_FACT,
                                status=LeakageStatus.CONFIRMED,
                                evidence={
                                    "time_column": time_column,
                                    "train_max_time": tr_max.isoformat(),
                                    "test_min_time": te_min.isoformat(),
                                    "test_rows_before_train_max": out_of_order,
                                },
                                explanation=(
                                    f"{out_of_order} test rows have '{time_column}' earlier than the latest "
                                    f"training timestamp ({tr_max.isoformat()}), confirming non-chronological date overlap."
                                ),
                                recommendation="Use a strict chronological split (TimeSeriesSplit or cutoff date) with no shuffling.",
                            )
                        )
                        findings.append(
                            Finding(
                                id="LEAK-TEMPORAL-IMPACT",
                                module="leakage",
                                title="Potential temporal leakage impact from interleaved date ranges",
                                severity=Severity.HIGH,
                                confidence=Confidence.MEDIUM,
                                category=Category.SUSPECTED_PROBLEM,
                                status=LeakageStatus.POTENTIAL,
                                evidence={
                                    "time_column": time_column,
                                    "test_rows_before_train_max": out_of_order,
                                },
                                explanation=(
                                    "Because train and test timestamps interleave, future-to-past patterns may leak "
                                    "into model predictions depending on temporal autocorrelation and lagged features."
                                ),
                                recommendation="Re-evaluate the model on a strictly forward-in-time holdout window to measure true generalization.",
                                limitations="Actual performance inflation depends on temporal autocorrelation and feature lag structure.",
                            )
                        )

        # 3. Feature-target correlation, MI, and single-feature model score (ALWAYS POTENTIAL)
        if target_col and target_col in sampled_train.columns:
            y_series = sampled_train[target_col]
            if pd.api.types.is_numeric_dtype(y_series):
                y_num = y_series.to_numpy(dtype=float)
            else:
                y_num, _ = pd.factorize(y_series)
                y_num = y_num.astype(float)

            valid_y = np.isfinite(y_num)
            is_multiclass = task_type == "classification" and len(np.unique(y_num[valid_y])) > 2
            numeric_feats = [
                c
                for c in feature_cols
                if pd.api.types.is_numeric_dtype(sampled_train[c]) and not pd.api.types.is_bool_dtype(sampled_train[c])
            ]
            # Exclude ID columns from correlation leak check
            id_set = set(id_columns or [])
            numeric_feats = [c for c in numeric_feats if str(c) not in id_set]

            suspicious_corr: dict[str, dict[str, float]] = {}
            for col in numeric_feats:
                x_vals = sampled_train[col].to_numpy(dtype=float)
                mask = valid_y & np.isfinite(x_vals)
                if mask.sum() < 10 or np.std(x_vals[mask]) < 1e-12 or np.std(y_num[mask]) < 1e-12:
                    continue
                if is_multiclass:
                    # Pearson/Spearman against arbitrary class codes is meaningless for multiclass targets;
                    # the correlation ratio (eta) measures how much of the feature's variance the class explains.
                    pearson_r = spearman_r = float("nan")
                    max_corr = _correlation_ratio(x_vals[mask], y_num[mask])
                else:
                    pearson_r = float(abs(np.corrcoef(x_vals[mask], y_num[mask])[0, 1]))
                    spearman_r = float(abs(stats.spearmanr(x_vals[mask], y_num[mask]).statistic))
                    max_corr = max(pearson_r, spearman_r)

                if max_corr >= cfg.leakage_corr_medium:
                    # Single-feature shallow tree score
                    sf_score = 0.0
                    X_col = x_vals[mask].reshape(-1, 1)
                    y_col = y_num[mask]
                    if task_type == "classification" and len(np.unique(y_col)) == 2:
                        clf = DecisionTreeClassifier(max_depth=2, random_state=cfg.seed)
                        clf.fit(X_col, y_col)
                        sf_score = float(roc_auc_score(y_col, clf.predict_proba(X_col)[:, 1]))
                        mi = float(mutual_info_classif(X_col, y_col, random_state=cfg.seed)[0])
                    elif task_type == "classification":
                        clf = DecisionTreeClassifier(max_depth=2, random_state=cfg.seed)
                        clf.fit(X_col, y_col)
                        sf_score = float(clf.score(X_col, y_col))
                        mi = float(mutual_info_classif(X_col, y_col, random_state=cfg.seed)[0])
                    else:
                        reg = DecisionTreeRegressor(max_depth=2, random_state=cfg.seed)
                        reg.fit(X_col, y_col)
                        sf_score = float(r2_score(y_col, reg.predict(X_col)))
                        mi = float(mutual_info_regression(X_col, y_col, random_state=cfg.seed)[0])

                    corroboration = []
                    if str(col) in suspicious_name_cols:
                        corroboration.append("feature name suggests target or future information")
                    if sf_score >= cfg.leakage_deterministic_score:
                        corroboration.append(
                            f"single-feature model is near-deterministic (score {sf_score:.3f} >= "
                            f"{cfg.leakage_deterministic_score})"
                        )
                    entry = {
                        "association_abs": round(max_corr, 4),
                        "association_method": "correlation_ratio" if is_multiclass else "pearson_spearman",
                        "mutual_info": round(mi, 4),
                        "single_feature_score": round(sf_score, 4),
                        "corroborated_by": corroboration,
                    }
                    if not is_multiclass:
                        entry["pearson_abs"] = round(pearson_r, 4)
                        entry["spearman_abs"] = round(spearman_r, 4)
                    suspicious_corr[str(col)] = entry

            if suspicious_corr:
                # Association alone never exceeds MEDIUM: a strong legitimate predictor looks identical.
                # HIGH requires corroboration (suspicious name or a near-deterministic single-feature model).
                has_high_corr = any(v["corroborated_by"] for v in suspicious_corr.values())
                findings.append(
                    Finding(
                        id="LEAK-ASSOCIATION",
                        module="leakage",
                        title="Suspiciously high feature-target association detected",
                        severity=Severity.HIGH if has_high_corr else Severity.MEDIUM,
                        confidence=Confidence.MEDIUM,
                        category=Category.SUSPECTED_PROBLEM,
                        status=LeakageStatus.POTENTIAL,
                        evidence={"features": suspicious_corr},
                        explanation=(
                            "One or more features show very high correlation, mutual information, or "
                            "single-feature predictive score with the target. Statistical association alone "
                            "cannot prove leakage—it may reflect a strong legitimate predictor or a post-outcome proxy."
                        ),
                        recommendation=(
                            "Audit the data-generation timeline for these features to confirm they are known "
                            "before the target event occurs."
                        ),
                        limitations="Correlation and single-feature scores are statistical signals, not causal proof of leakage.",
                    )
                )

    # 4. AST static analysis on Python source files
    ast_checked = 0
    for src_path in source_paths or []:
        p = Path(src_path)
        if p.exists() and p.is_file() and p.suffix == ".py":
            ast_checked += 1
            code = p.read_text(encoding="utf-8", errors="replace")
            findings.extend(analyze_code_leakage(code, file_label=p.name))
    metrics["ast_files_analyzed"] = ast_checked

    has_confirmed = any(f.status == LeakageStatus.CONFIRMED.value for f in findings)
    output.checks.append(
        CheckResult(
            check_name="leakage_detection",
            executed=True,
            passed=not has_confirmed,
            findings=findings,
        )
    )
    output.metrics = metrics
    return output
