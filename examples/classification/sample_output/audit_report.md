# ML Model Audit Report

**Generated:** 2026-12-12T11:42:40.443333+00:00
**Schema Version:** 1.0.0 | **Tool Version:** 1.0.0

> [!IMPORTANT]
> All 9 scheduled check(s) executed. Review findings and limitations below.

---

## 1. Executive Summary

- **Checks Executed:** 9 | **Checks Skipped:** 0
- **Findings by Severity:** CRITICAL=1, HIGH=1, MEDIUM=8, LOW=3, INFORMATIONAL=0
- **Leakage Status:** 1 CONFIRMED, 3 POTENTIAL
- **Classification Performance (test):** Accuracy=1.0000 (Dummy=0.8900), Macro-F1=1.0000, Balanced Accuracy=1.0000

## 2. Project Information

- **project_name:** `churn-classification-example`
- **task_type:** `classification`
- **target_column:** `churn`
- **time_column:** `None`
- **group_column:** `None`
- **id_columns:** `['customer_id']`
- **has_train_data:** `True`
- **has_test_data:** `True`
- **has_predictions:** `False`
- **has_model:** `True`
- **has_source_code:** `True`

## 3. Dataset Overview

- **Primary Split (train):** 300 rows, 6 columns (Sampled: 300)
- **Duplicate Rows (train):** 0 (0.00%)
- **Test Split:** 100 rows, 6 columns, Missing Values: {}
- **Class Imbalance Ratio:** 7.571:1 (Majority: `0`, Minority: `1`)
**Visualizations:**

![dataset_train_classes](dataset_train_classes.png)
![dataset_test_classes](dataset_test_classes.png)

## 4. Data Quality Findings

#### Measured Facts


### [DATA-IMBALANCE-MODERATE-TRAIN] Moderate class imbalance in target
- **Severity:** `MEDIUM` | **Confidence:** `HIGH` | **Category:** `MEASURED_FACT`
- **Explanation:** Majority-to-minority ratio is 7.57:1.
- **Recommendation:** Ensure stratified train/test splitting and report balanced accuracy, F1, and PR-AUC.
- **Evidence:**
```json
{
  "counts": {
    "0": 265,
    "1": 35
  },
  "percentages": {
    "0": 88.33,
    "1": 11.67
  },
  "majority_class": "0",
  "minority_class": "1",
  "imbalance_ratio": 7.571
}
```

### [DATA-IMBALANCE-MODERATE-TEST] Moderate class imbalance in target
- **Severity:** `MEDIUM` | **Confidence:** `HIGH` | **Category:** `MEASURED_FACT`
- **Explanation:** Majority-to-minority ratio is 8.09:1.
- **Recommendation:** Ensure stratified train/test splitting and report balanced accuracy, F1, and PR-AUC.
- **Evidence:**
```json
{
  "counts": {
    "0": 89,
    "1": 11
  },
  "percentages": {
    "0": 89.0,
    "1": 11.0
  },
  "majority_class": "0",
  "minority_class": "1",
  "imbalance_ratio": 8.091
}
```

#### Statistical Observations


### [DATA-OUTLIERS-TRAIN] Elevated outlier rate in numeric features
- **Severity:** `LOW` | **Confidence:** `MEDIUM` | **Category:** `STATISTICAL_OBSERVATION`
- **Explanation:** 1 numeric column(s) exceed 5% outliers under IQR.
- **Recommendation:** Verify whether outliers are measurement errors or legitimate heavy-tailed values; consider RobustScaler or tree-based models.
- **Evidence:**
```json
{
  "columns": {
    "post_churn_fee": {
      "count": 35,
      "ratio": 0.116667,
      "method": "iqr"
    }
  },
  "method": "iqr"
}
```

### [DATA-OUTLIERS-TEST] Elevated outlier rate in numeric features
- **Severity:** `LOW` | **Confidence:** `MEDIUM` | **Category:** `STATISTICAL_OBSERVATION`
- **Explanation:** 1 numeric column(s) exceed 5% outliers under IQR.
- **Recommendation:** Verify whether outliers are measurement errors or legitimate heavy-tailed values; consider RobustScaler or tree-based models.
- **Evidence:**
```json
{
  "columns": {
    "post_churn_fee": {
      "count": 11,
      "ratio": 0.11,
      "method": "iqr"
    }
  },
  "method": "iqr"
}
```

## 5. Data Leakage Assessment

#### Measured Facts


### [LEAK-AST-FIT-BEFORE-SPLIT] Preprocessing fit/fit_transform called before train_test_split
- **Severity:** `CRITICAL` | **Confidence:** `HIGH` | **Category:** `MEASURED_FACT` | **Status:** `CONFIRMED`
- **Explanation:** `fit_transform` is called at line 16 before `train_test_split` at line 18. Fitting scalers, imputers, encoders, or selectors on the full dataset leaks test-set distribution statistics into training.
- **Recommendation:** Move preprocessing inside a scikit-learn Pipeline/ColumnTransformer and fit only on training folds.
- **Evidence:**
```json
{
  "file": "train_model.py",
  "line": 16,
  "split_line": 18,
  "call": "scaler.fit_transform",
  "arguments": [
    "X"
  ]
}
```

#### Suspected Problems


### [LEAK-ASSOCIATION] Suspiciously high feature-target association detected
- **Severity:** `HIGH` | **Confidence:** `MEDIUM` | **Category:** `SUSPECTED_PROBLEM` | **Status:** `POTENTIAL`
- **Explanation:** One or more features show very high correlation, mutual information, or single-feature predictive score with the target. Statistical association alone cannot prove leakage—it may reflect a strong legitimate predictor or a post-outcome proxy.
- **Recommendation:** Audit the data-generation timeline for these features to confirm they are known before the target event occurs.
- **Limitations:** Correlation and single-feature scores are statistical signals, not causal proof of leakage.
- **Evidence:**
```json
{
  "features": {
    "post_churn_fee": {
      "association_abs": 0.999,
      "association_method": "pearson_spearman",
      "mutual_info": 0.3619,
      "single_feature_score": 1.0,
      "corroborated_by": [
        "feature name suggests target or future information",
        "single-feature model is near-deterministic (score 1.000 >= 0.99)"
      ],
      "pearson_abs": 0.999,
      "spearman_abs": 0.5561
    }
  }
}
```

### [LEAK-NAME-SUSPICIOUS] Feature names suggest potential target or future leakage
- **Severity:** `MEDIUM` | **Confidence:** `LOW` | **Category:** `SUSPECTED_PROBLEM` | **Status:** `POTENTIAL`
- **Explanation:** Column name(s) contain target-related or post-outcome tokens. Name alone does not confirm leakage; verify collection timing relative to prediction time.
- **Recommendation:** Confirm with domain owners that these features are available at inference time.
- **Evidence:**
```json
{
  "columns": [
    "post_churn_fee"
  ],
  "target_col": "churn"
}
```

## 6. Training Process Assessment

#### Measured Facts


### [TRAIN-NO-STRATIFY] Missing stratification in train_test_split for imbalanced target
- **Severity:** `MEDIUM` | **Confidence:** `HIGH` | **Category:** `MEASURED_FACT`
- **Explanation:** Imbalanced classification split without `stratify=y` risks skewed class proportions in test.
- **Recommendation:** Pass `stratify=y` to `train_test_split` or use `StratifiedKFold`.
- **Evidence:**
```json
{
  "file": "train_model.py",
  "line": 18
}
```

### [TRAIN-NO-SEED] Missing random_state in stochastic split or estimator calls
- **Severity:** `LOW` | **Confidence:** `HIGH` | **Category:** `MEASURED_FACT`
- **Explanation:** Calls without `random_state` produce non-deterministic splits or models across runs.
- **Recommendation:** Set an explicit integer `random_state` for reproducibility.
- **Evidence:**
```json
{
  "file": "train_model.py",
  "calls": [
    {
      "call": "train_test_split",
      "line": 18
    },
    {
      "call": "RandomForestClassifier",
      "line": 19
    }
  ]
}
```

#### Suspected Problems


### [TRAIN-NO-PIPELINE] No scikit-learn Pipeline or ColumnTransformer detected
- **Severity:** `MEDIUM` | **Confidence:** `MEDIUM` | **Category:** `SUSPECTED_PROBLEM`
- **Explanation:** No `Pipeline` or `ColumnTransformer` was found in the training script. Manual step-by-step preprocessing increases the risk of train-test leakage and train-serving skew.
- **Recommendation:** Wrap preprocessing and estimation inside `sklearn.pipeline.Pipeline` / `ColumnTransformer`.
- **Evidence:**
```json
{
  "file": "train_model.py"
}
```

## 7. Model Performance

### Classification Metrics
```json
{
  "split_name": "test",
  "is_binary": true,
  "classes": [
    "0",
    "1"
  ],
  "positive_label": "1",
  "accuracy": 1.0,
  "balanced_accuracy": 1.0,
  "mcc": 1.0,
  "precision": 1.0,
  "recall": 1.0,
  "f1": 1.0,
  "macro_precision": 1.0,
  "macro_recall": 1.0,
  "macro_f1": 1.0,
  "weighted_f1": 1.0,
  "sensitivity": 1.0,
  "specificity": 1.0,
  "dummy_baseline": {
    "strategy": "most_frequent",
    "accuracy": 0.89,
    "balanced_accuracy": 0.5,
    "macro_f1": 0.4708994708994709,
    "accuracy_lift": 0.10999999999999999,
    "macro_f1_lift": 0.5291005291005291
  },
  "confusion_matrix": [
    [
      89,
      0
    ],
    [
      0,
      11
    ]
  ],
  "probability_metrics": {
    "roc_auc": 1.0,
    "pr_auc": 1.0,
    "log_loss": 0.007279222120513485,
    "brier_score": 0.0005080000000000001,
    "ece": 0.06621212121212171,
    "best_f1_threshold": 0.5,
    "best_f1_at_threshold": 1.0,
    "proba_min": 1e-15,
    "proba_median": 1e-15,
    "proba_max": 0.999999999999999
  }
}
```


**Visualizations:**

![classification_test_cm](classification_test_cm.png)
![classification_test_roc_pr](classification_test_roc_pr.png)
![classification_test_calibration](classification_test_calibration.png)

#### Statistical Observations


### [CLF-IMBALANCE-ACC] Accuracy is misleading under class imbalance
- **Severity:** `MEDIUM` | **Confidence:** `HIGH` | **Category:** `STATISTICAL_OBSERVATION`
- **Explanation:** Target classes are imbalanced (8.09:1). A majority-class dummy baseline already achieves 89.00% accuracy. Relying on accuracy masks poor minority-class recall; precision, recall, F1, balanced accuracy, and PR-AUC are more informative.
- **Recommendation:** Evaluate and optimize using PR-AUC, macro/minority F1, and recall at operational thresholds.
- **Evidence:**
```json
{
  "imbalance_ratio": 8.091,
  "accuracy": 1.0,
  "dummy_accuracy": 0.89,
  "balanced_accuracy": 1.0,
  "macro_f1": 1.0,
  "recall": 1.0
}
```

#### Suspected Problems


### [CLF-PERFECT-SCORE] Suspiciously near-perfect test performance detected
- **Severity:** `MEDIUM` | **Confidence:** `LOW` | **Category:** `SUSPECTED_PROBLEM` | **Status:** `POTENTIAL`
- **Explanation:** Test performance (accuracy=1.0000, macro-F1=1.0000) meets or exceeds 0.995 compared to the dummy baseline (accuracy=0.8900). Near-perfect scores on real-world tabular data often indicate target leakage or train-test overlap, though trivial separable tasks are possible.
- **Recommendation:** Verify train-test independence, check for duplicate rows, and audit top features for post-outcome leakage.
- **Evidence:**
```json
{
  "accuracy": 1.0,
  "macro_f1": 1.0,
  "roc_auc": 1.0,
  "dummy_accuracy": 0.89,
  "dummy_macro_f1": 0.4709,
  "threshold": 0.995
}
```

## 8. Overfitting and Underfitting Analysis

```json
{
  "metric_name": "macro_f1",
  "train_score": 1.0,
  "val_score": 1.0,
  "train_val_gap": 0.0,
  "baseline_score": 0.4708994708994709,
  "cv_mean": null,
  "cv_std": 0.0,
  "is_overfitting": false,
  "is_underfitting": false,
  "complexity_indicators": {
    "estimator_type": "RandomForestClassifier",
    "n_estimators": 50,
    "max_depth": null,
    "min_samples_leaf": 1,
    "n_features_in_": 4,
    "n_train_samples": 300,
    "n_features": 4
  },
  "learning_curve": {
    "train_sizes": [
      40,
      80,
      120,
      160,
      200
    ],
    "train_mean": [
      1.0,
      1.0,
      1.0,
      1.0,
      1.0
    ],
    "val_mean": [
      0.8522,
      1.0,
      1.0,
      1.0,
      1.0
    ]
  }
}
```


**Visualizations:**

![diagnostics_learning_curve](diagnostics_learning_curve.png)

No overfitting/underfitting issues flagged.

## 9. Explainability Findings

```json
{
  "permutation_importance_normalized": {
    "post_churn_fee": 1.0,
    "tenure_months": 0.0,
    "monthly_spend": 0.0,
    "support_tickets": 0.0
  },
  "builtin_importance_kind": "feature_importances_",
  "builtin_importance_normalized": {
    "post_churn_fee": 0.900045,
    "monthly_spend": 0.049357,
    "support_tickets": 0.026188,
    "tenure_months": 0.02441
  },
  "importance_rank_correlation": 0.7745966692414834,
  "shap_status": "not_installed",
  "causality_disclaimer": "Feature importance measures predictive association, not causal effect."
}
```


**Visualizations:**

![explainability_permutation_importance](explainability_permutation_importance.png)

#### Statistical Observations


### [EXP-DOMINANT-FEATURE] Single feature dominates model predictions
- **Severity:** `MEDIUM` | **Confidence:** `HIGH` | **Category:** `STATISTICAL_OBSERVATION`
- **Explanation:** Feature 'post_churn_fee' accounts for 100.0% of total normalized permutation importance. Note: importance reflects predictive reliance, not causation.
- **Recommendation:** Verify that this dominant feature is not a leakage proxy and check model resilience if it is unavailable.
- **Evidence:**
```json
{
  "top_feature": "post_churn_fee",
  "normalized_permutation_importance": 1.0,
  "threshold": 0.5
}
```

## 10. Reliability Assessment

```json
{
  "deterministic": true,
  "noise_sensitivity": 0.0,
  "handles_missing_inputs": true,
  "missing_input_error": null
}
```

No robustness issues flagged.

## 11. Critical Issues

### [LEAK-AST-FIT-BEFORE-SPLIT] Preprocessing fit/fit_transform called before train_test_split
- **Severity:** `CRITICAL` | **Confidence:** `HIGH` | **Category:** `MEASURED_FACT` | **Status:** `CONFIRMED`
- **Explanation:** `fit_transform` is called at line 16 before `train_test_split` at line 18. Fitting scalers, imputers, encoders, or selectors on the full dataset leaks test-set distribution statistics into training.
- **Recommendation:** Move preprocessing inside a scikit-learn Pipeline/ColumnTransformer and fit only on training folds.
- **Evidence:**
```json
{
  "file": "train_model.py",
  "line": 16,
  "split_line": 18,
  "call": "scaler.fit_transform",
  "arguments": [
    "X"
  ]
}
```

### [LEAK-ASSOCIATION] Suspiciously high feature-target association detected
- **Severity:** `HIGH` | **Confidence:** `MEDIUM` | **Category:** `SUSPECTED_PROBLEM` | **Status:** `POTENTIAL`
- **Explanation:** One or more features show very high correlation, mutual information, or single-feature predictive score with the target. Statistical association alone cannot prove leakage—it may reflect a strong legitimate predictor or a post-outcome proxy.
- **Recommendation:** Audit the data-generation timeline for these features to confirm they are known before the target event occurs.
- **Limitations:** Correlation and single-feature scores are statistical signals, not causal proof of leakage.
- **Evidence:**
```json
{
  "features": {
    "post_churn_fee": {
      "association_abs": 0.999,
      "association_method": "pearson_spearman",
      "mutual_info": 0.3619,
      "single_feature_score": 1.0,
      "corroborated_by": [
        "feature name suggests target or future information",
        "single-feature model is near-deterministic (score 1.000 >= 0.99)"
      ],
      "pearson_abs": 0.999,
      "spearman_abs": 0.5561
    }
  }
}
```

## 12. Improvement Recommendations

- **[CRITICAL] (LEAK-AST-FIT-BEFORE-SPLIT):** Move preprocessing inside a scikit-learn Pipeline/ColumnTransformer and fit only on training folds.
- **[HIGH] (LEAK-ASSOCIATION):** Audit the data-generation timeline for these features to confirm they are known before the target event occurs.
- **[MEDIUM] (DATA-IMBALANCE-MODERATE-TRAIN):** Ensure stratified train/test splitting and report balanced accuracy, F1, and PR-AUC.
- **[MEDIUM] (LEAK-NAME-SUSPICIOUS):** Confirm with domain owners that these features are available at inference time.
- **[MEDIUM] (TRAIN-NO-STRATIFY):** Pass `stratify=y` to `train_test_split` or use `StratifiedKFold`.
- **[MEDIUM] (TRAIN-NO-PIPELINE):** Wrap preprocessing and estimation inside `sklearn.pipeline.Pipeline` / `ColumnTransformer`.
- **[MEDIUM] (CLF-IMBALANCE-ACC):** Evaluate and optimize using PR-AUC, macro/minority F1, and recall at operational thresholds.
- **[MEDIUM] (CLF-PERFECT-SCORE):** Verify train-test independence, check for duplicate rows, and audit top features for post-outcome leakage.
- **[MEDIUM] (EXP-DOMINANT-FEATURE):** Verify that this dominant feature is not a leakage proxy and check model resilience if it is unavailable.
- **[LOW] (DATA-OUTLIERS-TRAIN):** Verify whether outliers are measurement errors or legitimate heavy-tailed values; consider RobustScaler or tree-based models.
- **[LOW] (TRAIN-NO-SEED):** Set an explicit integer `random_state` for reproducibility.

## 13. Audit Limitations

- Feature importance measures association with model predictions, not causal effect.
- Optional 'shap' package is not installed; SHAP values were not computed.
- Robustness checks test local Gaussian perturbation on numeric features and single-row NaN handling; they do not test adversarial attacks or long-term distribution drift.

## 14. Final Assessment

**Verdict:** FAIL / DO NOT DEPLOY AS-IS: Critical issues or confirmed data leakage detected.
