"""Classification performance, calibration, threshold, and baseline auditor."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.dummy import DummyClassifier
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    classification_report,
    confusion_matrix,
    f1_score,
    log_loss,
    matthews_corrcoef,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

from auditor.config import AuditConfig
from auditor.schema import Category, CheckResult, Confidence, Finding, LeakageStatus, Severity
from auditor.utils.plotting import save_figure


@dataclass
class ClassificationAuditOutput:
    """Structured output from the classification auditor."""

    checks: list[CheckResult] = field(default_factory=list)
    metrics: dict[str, Any] = field(default_factory=dict)
    artifacts: list[str] = field(default_factory=list)
    limitations: list[str] = field(default_factory=list)


def _resolve_binary_pos_label(classes: np.ndarray, positive_label: Any = None) -> Any:
    """Resolve positive class label for binary classification."""
    if positive_label is not None:
        if positive_label in classes:
            return positive_label
        # Try string/int coercion match
        for c in classes:
            if str(c) == str(positive_label):
                return c
    if 1 in classes:
        return 1
    if "1" in classes:
        return "1"
    if True in classes:
        return True
    return classes[-1]


def audit_classification(
    y_true: np.ndarray | pd.Series | list[Any],
    y_pred: np.ndarray | pd.Series | list[Any],
    y_proba: np.ndarray | pd.DataFrame | pd.Series | None = None,
    classes: list[Any] | np.ndarray | None = None,
    positive_label: Any = None,
    y_train: np.ndarray | pd.Series | list[Any] | None = None,
    config: AuditConfig | None = None,
    output_dir: str | Path | None = None,
    split_name: str = "test",
) -> ClassificationAuditOutput:
    """Audit classification predictions (binary or multiclass) against a dummy baseline."""
    cfg = config or AuditConfig()
    output = ClassificationAuditOutput()

    yt = np.asarray(y_true)
    yp = np.asarray(y_pred)
    if len(yt) == 0:
        output.checks.append(
            CheckResult(
                check_name="classification_performance",
                executed=False,
                passed=None,
                skipped_reason="Empty y_true array provided.",
            )
        )
        return output

    unique_classes = np.unique(np.concatenate([yt, yp])) if classes is None else np.asarray(classes)
    is_binary = len(unique_classes) == 2

    findings: list[Finding] = []

    # Core discrete metrics
    acc = float(accuracy_score(yt, yp))
    bal_acc = float(balanced_accuracy_score(yt, yp))
    mcc = float(matthews_corrcoef(yt, yp))
    macro_f1 = float(f1_score(yt, yp, average="macro", zero_division=0))
    weighted_f1 = float(f1_score(yt, yp, average="weighted", zero_division=0))
    macro_prec = float(precision_score(yt, yp, average="macro", zero_division=0))
    macro_rec = float(recall_score(yt, yp, average="macro", zero_division=0))

    cm = confusion_matrix(yt, yp, labels=unique_classes)
    cls_report = classification_report(
        yt, yp, labels=unique_classes, output_dict=True, zero_division=0
    )

    # Sensitivity & specificity
    if is_binary:
        pos_label = _resolve_binary_pos_label(unique_classes, positive_label)
        neg_label = [c for c in unique_classes if c != pos_label][0]
        yt_bin = (yt == pos_label).astype(int)
        yp_bin = (yp == pos_label).astype(int)
        tn, fp, fn, tp = confusion_matrix(yt_bin, yp_bin, labels=[0, 1]).ravel()
        sensitivity = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0
        specificity = float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0
        binary_precision = float(precision_score(yt_bin, yp_bin, zero_division=0))
        binary_recall = sensitivity
        binary_f1 = float(f1_score(yt_bin, yp_bin, zero_division=0))
    else:
        pos_label = None
        neg_label = None
        # Macro-averaged one-vs-rest specificity and sensitivity
        sens_list, spec_list = [], []
        for idx in range(len(unique_classes)):
            tp_i = cm[idx, idx]
            fn_i = cm[idx, :].sum() - tp_i
            fp_i = cm[:, idx].sum() - tp_i
            tn_i = cm.sum() - (tp_i + fn_i + fp_i)
            sens_list.append(tp_i / (tp_i + fn_i) if (tp_i + fn_i) > 0 else 0.0)
            spec_list.append(tn_i / (tn_i + fp_i) if (tn_i + fp_i) > 0 else 0.0)
        sensitivity = float(np.mean(sens_list))
        specificity = float(np.mean(spec_list))
        binary_precision = macro_prec
        binary_recall = macro_rec
        binary_f1 = macro_f1

    # Dummy baseline comparison
    dummy = DummyClassifier(strategy="most_frequent")
    fit_y = np.asarray(y_train) if y_train is not None else yt
    dummy.fit(np.zeros((len(fit_y), 1)), fit_y)
    dummy_pred = dummy.predict(np.zeros((len(yt), 1)))
    dummy_acc = float(accuracy_score(yt, dummy_pred))
    dummy_macro_f1 = float(f1_score(yt, dummy_pred, average="macro", zero_division=0))
    dummy_bal_acc = float(balanced_accuracy_score(yt, dummy_pred))

    acc_lift = acc - dummy_acc
    macro_f1_lift = macro_f1 - dummy_macro_f1

    # Class imbalance check
    _, class_counts = np.unique(yt, return_counts=True)
    imbalance_ratio = float(class_counts.max() / max(1, class_counts.min()))
    if imbalance_ratio >= cfg.imbalance_warn_ratio:
        severe_silent_failure = (
            imbalance_ratio >= cfg.imbalance_high_ratio
            and is_binary
            and binary_recall <= cfg.near_zero_recall_threshold
        )
        findings.append(
            Finding(
                id="CLF-IMBALANCE-ACC",
                module="classification",
                title="Accuracy is misleading under class imbalance",
                severity=Severity.HIGH if severe_silent_failure else Severity.MEDIUM,
                confidence=Confidence.HIGH,
                category=Category.STATISTICAL_OBSERVATION,
                evidence={
                    "imbalance_ratio": round(imbalance_ratio, 3),
                    "accuracy": round(acc, 4),
                    "dummy_accuracy": round(dummy_acc, 4),
                    "balanced_accuracy": round(bal_acc, 4),
                    "macro_f1": round(macro_f1, 4),
                    "recall": round(binary_recall, 4),
                },
                explanation=(
                    f"Target classes are imbalanced ({imbalance_ratio:.2f}:1). A majority-class dummy "
                    f"baseline already achieves {dummy_acc:.2%} accuracy. Relying on accuracy masks poor "
                    "minority-class recall; precision, recall, F1, balanced accuracy, and PR-AUC are more informative."
                ),
                recommendation="Evaluate and optimize using PR-AUC, macro/minority F1, and recall at operational thresholds.",
            )
        )

    if is_binary and binary_recall <= cfg.near_zero_recall_threshold:
        findings.append(
            Finding(
                id="CLF-ZERO-RECALL",
                module="classification",
                title="Zero or near-zero positive-class recall",
                severity=Severity.HIGH,
                confidence=Confidence.HIGH,
                category=Category.MEASURED_FACT,
                evidence={
                    "positive_label": str(pos_label),
                    "recall": round(binary_recall, 4),
                    "precision": round(binary_precision, 4),
                    "f1": round(binary_f1, 4),
                    "accuracy": round(acc, 4),
                    "dummy_accuracy": round(dummy_acc, 4),
                },
                explanation=(
                    f"Positive-class recall is {binary_recall:.4f} (<= {cfg.near_zero_recall_threshold:.2f}), "
                    f"meaning the classifier misses virtually all '{pos_label}' instances even if accuracy is {acc:.2%}."
                ),
                recommendation="Lower the decision threshold, use class_weight='balanced', or inspect feature separation and PR-AUC.",
            )
        )

    if macro_f1_lift < cfg.baseline_min_lift and (bal_acc - dummy_bal_acc) < cfg.baseline_min_lift:
        findings.append(
            Finding(
                id="CLF-BELOW-BASELINE",
                module="classification",
                title="Model performs near or below majority-class baseline",
                severity=Severity.HIGH,
                confidence=Confidence.HIGH,
                category=Category.MEASURED_FACT,
                evidence={
                    "accuracy": round(acc, 4),
                    "dummy_accuracy": round(dummy_acc, 4),
                    "macro_f1": round(macro_f1, 4),
                    "dummy_macro_f1": round(dummy_macro_f1, 4),
                    "balanced_accuracy": round(bal_acc, 4),
                },
                explanation=(
                    f"Model macro-F1 ({macro_f1:.3f}) improves on the dummy baseline ({dummy_macro_f1:.3f}) "
                    f"by only {macro_f1_lift:.3f}, below the minimum expected lift ({cfg.baseline_min_lift})."
                ),
                recommendation="Inspect feature signal, class weighting, decision threshold, and potential underfitting.",
            )
        )

    # Probability-based metrics
    prob_metrics: dict[str, Any] = {}
    prob_check: CheckResult
    if y_proba is None:
        prob_check = CheckResult(
            check_name="classification_probabilities_and_calibration",
            executed=False,
            passed=None,
            skipped_reason="No predicted probabilities (y_proba) provided; ROC-AUC, PR-AUC, log loss, and calibration skipped.",
        )
        output.limitations.append(
            "Probability-based classification metrics (ROC-AUC, PR-AUC, log loss, Brier score, calibration) "
            "were skipped because y_proba was not provided."
        )
    else:
        proba_arr = np.asarray(y_proba, dtype=float)
        if is_binary:
            if proba_arr.ndim == 2 and proba_arr.shape[1] >= 2:
                pos_idx = list(unique_classes).index(pos_label) if pos_label in unique_classes else 1
                pos_proba = proba_arr[:, pos_idx]
            else:
                pos_proba = proba_arr.ravel()
            pos_proba = np.clip(pos_proba, 1e-15, 1.0 - 1e-15)

            roc_auc = float(roc_auc_score(yt_bin, pos_proba))
            pr_auc = float(average_precision_score(yt_bin, pos_proba))
            ll = float(log_loss(yt_bin, pos_proba, labels=[0, 1]))
            brier = float(brier_score_loss(yt_bin, pos_proba))

            n_bins = min(cfg.calibration_bins, max(2, len(yt_bin) // 5))
            prob_true, prob_pred = calibration_curve(yt_bin, pos_proba, n_bins=n_bins, strategy="uniform")
            ece = float(np.mean(np.abs(prob_true - prob_pred))) if len(prob_true) > 0 else 0.0

            # Threshold sweep
            best_t, best_f1 = 0.5, binary_f1
            for t in np.linspace(0.1, 0.9, 17):
                t_f1 = float(f1_score(yt_bin, (pos_proba >= t).astype(int), zero_division=0))
                if t_f1 > best_f1:
                    best_f1 = t_f1
                    best_t = float(round(t, 2))

            prob_metrics = {
                "roc_auc": roc_auc,
                "pr_auc": pr_auc,
                "log_loss": ll,
                "brier_score": brier,
                "ece": ece,
                "best_f1_threshold": best_t,
                "best_f1_at_threshold": best_f1,
                "proba_min": float(np.min(pos_proba)),
                "proba_median": float(np.median(pos_proba)),
                "proba_max": float(np.max(pos_proba)),
            }
            if best_f1 - binary_f1 >= cfg.threshold_f1_gain_min and best_t != 0.5:
                findings.append(
                    Finding(
                        id="CLF-THRESHOLD",
                        module="classification",
                        title="Default 0.50 threshold is suboptimal for F1",
                        severity=Severity.LOW,
                        confidence=Confidence.MEDIUM,
                        category=Category.STATISTICAL_OBSERVATION,
                        evidence={
                            "f1_at_0_5": round(binary_f1, 4),
                            "best_threshold": best_t,
                            "f1_at_best_threshold": round(best_f1, 4),
                        },
                        explanation=(
                            f"Adjusting the decision threshold from 0.50 to {best_t:.2f} improves F1 "
                            f"from {binary_f1:.3f} to {best_f1:.3f}."
                        ),
                        recommendation="Tune the decision threshold on a validation fold aligned with business precision/recall costs.",
                    )
                )
            if ece >= cfg.ece_warn_threshold:
                findings.append(
                    Finding(
                        id="CLF-CALIBRATION",
                        module="classification",
                        title="Poor probability calibration detected",
                        severity=Severity.MEDIUM,
                        confidence=Confidence.MEDIUM,
                        category=Category.STATISTICAL_OBSERVATION,
                        evidence={"ece": round(ece, 4), "brier_score": round(brier, 4)},
                        explanation=f"Expected Calibration Error (ECE) is {ece:.3f}, indicating over- or under-confident probabilities.",
                        recommendation="Apply CalibratedClassifierCV (Platt scaling or isotonic regression) on held-out folds.",
                    )
                )
        else:
            # Multiclass probabilities
            proba_clipped = np.clip(proba_arr, 1e-15, 1.0 - 1e-15)
            proba_clipped = proba_clipped / proba_clipped.sum(axis=1, keepdims=True)
            roc_auc = float(roc_auc_score(yt, proba_clipped, multi_class="ovr", average="macro", labels=unique_classes))
            ll = float(log_loss(yt, proba_clipped, labels=unique_classes))
            prob_metrics = {
                "roc_auc_ovr_macro": roc_auc,
                "log_loss": ll,
            }

        prob_check = CheckResult(
            check_name="classification_probabilities_and_calibration",
            executed=True,
            passed=True,
            findings=[],
        )

    # Suspiciously near-perfect test performance check (never triggered by trivial majority-class accuracy)
    roc_val = prob_metrics.get("roc_auc") or prob_metrics.get("roc_auc_ovr_macro")
    near_perfect = (
        macro_f1 >= cfg.suspicious_perfect_score_threshold
        or (roc_val is not None and roc_val >= cfg.suspicious_perfect_score_threshold)
        or (acc >= cfg.suspicious_perfect_score_threshold and imbalance_ratio < cfg.imbalance_high_ratio)
    )
    if near_perfect:
        findings.append(
            Finding(
                id="CLF-PERFECT-SCORE",
                module="classification",
                title="Suspiciously near-perfect test performance detected",
                severity=Severity.MEDIUM,
                confidence=Confidence.LOW,
                category=Category.SUSPECTED_PROBLEM,
                status=LeakageStatus.POTENTIAL,
                evidence={
                    "accuracy": round(acc, 4),
                    "macro_f1": round(macro_f1, 4),
                    "roc_auc": round(roc_val, 4) if roc_val is not None else None,
                    "dummy_accuracy": round(dummy_acc, 4),
                    "dummy_macro_f1": round(dummy_macro_f1, 4),
                    "threshold": cfg.suspicious_perfect_score_threshold,
                },
                explanation=(
                    f"Test performance (accuracy={acc:.4f}, macro-F1={macro_f1:.4f}) meets or exceeds "
                    f"{cfg.suspicious_perfect_score_threshold:.3f} compared to the dummy baseline "
                    f"(accuracy={dummy_acc:.4f}). Near-perfect scores on real-world tabular data often "
                    "indicate target leakage or train-test overlap, though trivial separable tasks are possible."
                ),
                recommendation="Verify train-test independence, check for duplicate rows, and audit top features for post-outcome leakage.",
            )
        )

    # Plots
    if output_dir is not None:
        out_path = Path(output_dir)
        fig, ax = plt.subplots(figsize=(5.5, 4.5))
        im = ax.imshow(cm, interpolation="nearest", cmap="Blues")
        fig.colorbar(im, ax=ax)
        tick_labels = [str(c) for c in unique_classes]
        ax.set_xticks(range(len(tick_labels)))
        ax.set_yticks(range(len(tick_labels)))
        ax.set_xticklabels(tick_labels, rotation=45, ha="right")
        ax.set_yticklabels(tick_labels)
        ax.set_xlabel("Predicted label")
        ax.set_ylabel("True label")
        ax.set_title(f"Confusion Matrix ({split_name})")
        for i in range(cm.shape[0]):
            for j in range(cm.shape[1]):
                ax.text(j, i, str(cm[i, j]), ha="center", va="center", color="black")
        output.artifacts.append(save_figure(fig, out_path / f"classification_{split_name}_cm.png"))

        if y_proba is not None and is_binary:
            fpr, tpr, _ = roc_curve(yt_bin, pos_proba)
            prec_curve, rec_curve, _ = precision_recall_curve(yt_bin, pos_proba)
            fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))
            ax1.plot(fpr, tpr, label=f"ROC-AUC = {prob_metrics['roc_auc']:.3f}")
            ax1.plot([0, 1], [0, 1], linestyle="--", color="gray")
            ax1.set_xlabel("False Positive Rate")
            ax1.set_ylabel("True Positive Rate")
            ax1.set_title("ROC Curve")
            ax1.legend(loc="lower right")

            ax2.plot(rec_curve, prec_curve, label=f"PR-AUC = {prob_metrics['pr_auc']:.3f}")
            ax2.set_xlabel("Recall")
            ax2.set_ylabel("Precision")
            ax2.set_title("Precision-Recall Curve")
            ax2.legend(loc="lower left")
            output.artifacts.append(save_figure(fig, out_path / f"classification_{split_name}_roc_pr.png"))

            fig, ax = plt.subplots(figsize=(5.5, 4.5))
            ax.plot(prob_pred, prob_true, marker="o", label="Model")
            ax.plot([0, 1], [0, 1], linestyle="--", color="gray", label="Perfectly calibrated")
            ax.set_xlabel("Mean Predicted Probability")
            ax.set_ylabel("Fraction of Positives")
            ax.set_title(f"Calibration Curve (ECE={prob_metrics['ece']:.3f})")
            ax.legend(loc="upper left")
            output.artifacts.append(save_figure(fig, out_path / f"classification_{split_name}_calibration.png"))

    has_high = any(f.severity in {Severity.CRITICAL.value, Severity.HIGH.value} for f in findings)
    output.checks.append(
        CheckResult(
            check_name="classification_performance",
            executed=True,
            passed=not has_high,
            findings=findings,
        )
    )
    output.checks.append(prob_check)

    output.metrics = {
        "split_name": split_name,
        "is_binary": is_binary,
        "classes": [str(c) for c in unique_classes],
        "positive_label": str(pos_label) if pos_label is not None else None,
        "accuracy": acc,
        "balanced_accuracy": bal_acc,
        "mcc": mcc,
        "precision": binary_precision,
        "recall": binary_recall,
        "f1": binary_f1,
        "macro_precision": macro_prec,
        "macro_recall": macro_rec,
        "macro_f1": macro_f1,
        "weighted_f1": weighted_f1,
        "sensitivity": sensitivity,
        "specificity": specificity,
        "dummy_baseline": {
            "strategy": "most_frequent",
            "accuracy": dummy_acc,
            "balanced_accuracy": dummy_bal_acc,
            "macro_f1": dummy_macro_f1,
            "accuracy_lift": acc_lift,
            "macro_f1_lift": macro_f1_lift,
        },
        "confusion_matrix": cm.tolist(),
        "classification_report": cls_report,
        "probability_metrics": prob_metrics,
    }
    return output
