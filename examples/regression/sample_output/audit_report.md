# ML Model Audit Report

**Generated:** 2026-12-12T11:42:43.673184+00:00
**Schema Version:** 1.0.0 | **Tool Version:** 1.0.0

> [!IMPORTANT]
> **INCOMPLETE AUDIT WARNING:** 3 check(s) did not execute and are NOT marked as passed: `overfitting_diagnostics` (Requires both train and test/validation scores (via fitted model + splits or predictions with split column).), `explainability_audit` (Fitted model and feature matrix X/y not provided.), `robustness_reliability` (Fitted model and feature matrix X not provided.).

---

## 1. Executive Summary

- **Checks Executed:** 5 | **Checks Skipped:** 3
- **Findings by Severity:** CRITICAL=0, HIGH=4, MEDIUM=2, LOW=0, INFORMATIONAL=0
- **Leakage Status:** 2 CONFIRMED, 1 POTENTIAL
- **Regression Performance (test):** RMSE=6.4891 (Dummy=14.7040), MAE=5.2201, R2=0.6389

## 2. Project Information

- **project_name:** `aqi-regression-example`
- **task_type:** `regression`
- **target_column:** `aqi`
- **time_column:** `date`
- **group_column:** `None`
- **id_columns:** `[]`
- **has_train_data:** `True`
- **has_test_data:** `True`
- **has_predictions:** `True`
- **has_model:** `False`
- **has_source_code:** `True`

## 3. Dataset Overview

- **Primary Split (train):** 270 rows, 5 columns (Sampled: 270)
- **Duplicate Rows (train):** 0 (0.00%)
- **Test Split:** 95 rows, 5 columns, Missing Values: {}

## 4. Data Quality Findings

No data quality issues flagged in executed dataset checks.

## 5. Data Leakage Assessment

#### Measured Facts


### [LEAK-DUP-ROWS] Exact duplicate feature rows shared between train and test
- **Severity:** `HIGH` | **Confidence:** `HIGH` | **Category:** `MEASURED_FACT` | **Status:** `CONFIRMED`
- **Explanation:** 5 test rows have identical feature vectors in the training set. The compared columns uniquely identify training rows, so these are duplicated records, which inflate test metrics through memorization.
- **Recommendation:** Deduplicate records before splitting into train and test sets.
- **Evidence:**
```json
{
  "overlapping_test_rows": 5,
  "test_rows": 95,
  "overlap_ratio": 0.052632,
  "features_compared": 4,
  "train_unique_row_ratio": 1.0,
  "label_agreement_among_matches": 1.0
}
```

### [LEAK-TEMPORAL-OVERLAP] Temporal split overlap: train and test date ranges interleave
- **Severity:** `HIGH` | **Confidence:** `HIGH` | **Category:** `MEASURED_FACT` | **Status:** `CONFIRMED`
- **Explanation:** 4 test rows have 'date' earlier than the latest training timestamp (2024-09-26T00:00:00), confirming non-chronological date overlap.
- **Recommendation:** Use a strict chronological split (TimeSeriesSplit or cutoff date) with no shuffling.
- **Evidence:**
```json
{
  "time_column": "date",
  "train_max_time": "2024-09-26T00:00:00",
  "test_min_time": "2024-09-22T00:00:00",
  "test_rows_before_train_max": 4
}
```

#### Suspected Problems


### [LEAK-TEMPORAL-IMPACT] Potential temporal leakage impact from interleaved date ranges
- **Severity:** `HIGH` | **Confidence:** `MEDIUM` | **Category:** `SUSPECTED_PROBLEM` | **Status:** `POTENTIAL`
- **Explanation:** Because train and test timestamps interleave, future-to-past patterns may leak into model predictions depending on temporal autocorrelation and lagged features.
- **Recommendation:** Re-evaluate the model on a strictly forward-in-time holdout window to measure true generalization.
- **Limitations:** Actual performance inflation depends on temporal autocorrelation and feature lag structure.
- **Evidence:**
```json
{
  "time_column": "date",
  "test_rows_before_train_max": 4
}
```

## 6. Training Process Assessment

#### Measured Facts


### [TRAIN-SHUFFLE-TIME] Random shuffling used on time-ordered data in train_test_split
- **Severity:** `HIGH` | **Confidence:** `HIGH` | **Category:** `MEASURED_FACT`
- **Explanation:** `train_test_split` shuffles by default. On time-series/temporal data, random splitting leaks future patterns into training.
- **Recommendation:** Use chronological splitting (TimeSeriesSplit or shuffle=False after sorting by time).
- **Evidence:**
```json
{
  "file": "train_model.py",
  "line": 13,
  "shuffle": "default(True)/True"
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

### Regression Scale Interpretation
- On the target scale (mean=64.31 target units, std=10.80 target units), **RMSE is 6.49 target units** (10.1% of target mean, 60.1% of target std) and **MAE is 5.22 target units** (8.1% of target mean, 48.3% of target std).
- Compared to a mean-predictor baseline (RMSE=14.70, MAE=11.91), the model achieves an RMSE skill score of **0.559**.

### Regression Metrics
```json
{
  "split_name": "test",
  "n_samples": 95,
  "mae": 5.220092241769886,
  "mse": 42.10889905903561,
  "rmse": 6.489137004181343,
  "r2": 0.6389372439628437,
  "adjusted_r2": 0.6228900103611923,
  "mape_percent": 8.343031923507269,
  "mape_zero_targets_excluded": 0,
  "median_absolute_error": 4.24406975230189,
  "explained_variance": 0.6634358699844458,
  "target_mean": 64.31178947368421,
  "target_std": 10.799299780316886,
  "rmse_pct_of_std": 60.088497737683234,
  "mae_pct_of_std": 48.33732138156009,
  "rmse_pct_of_mean": 10.090120423156064,
  "mae_pct_of_mean": 8.116851178438907,
  "dummy_baseline": {
    "strategy": "mean",
    "rmse": 14.703964148912803,
    "mae": 11.907178557504865,
    "rmse_skill": 0.5586811190191087
  },
  "residuals": {
    "mean": 1.6903103903414576,
    "std": 6.265121694216267,
    "skew": -0.0647411464240462,
    "kurtosis": -0.6101323325752506,
    "heteroscedasticity_spearman": -0.1503480478173063,
    "heteroscedasticity_pvalue": 0.14586523444487481,
    "influential_outlier_count": 0
  }
}
```


**Visualizations:**

![regression_test_actual_vs_pred](regression_test_actual_vs_pred.png)
![regression_test_residuals](regression_test_residuals.png)
![regression_test_qq](regression_test_qq.png)

#### Statistical Observations


### [REG-BIAS] Systematic prediction bias detected in residuals
- **Severity:** `MEDIUM` | **Confidence:** `HIGH` | **Category:** `STATISTICAL_OBSERVATION`
- **Explanation:** Mean residual (1.6903) is 15.7% of target std, indicating systematic under- or over-prediction.
- **Recommendation:** Check for distribution shift between train and test, or missing intercept/calibration.
- **Evidence:**
```json
{
  "mean_residual": 1.6903,
  "target_std": 10.7993,
  "bias_to_std_ratio": 0.1565
}
```

## 8. Overfitting and Underfitting Analysis

No overfitting/underfitting issues flagged.

## 9. Explainability Findings

No explainability anomalies flagged.

## 10. Reliability Assessment

No robustness issues flagged.

## 11. Critical Issues

### [LEAK-DUP-ROWS] Exact duplicate feature rows shared between train and test
- **Severity:** `HIGH` | **Confidence:** `HIGH` | **Category:** `MEASURED_FACT` | **Status:** `CONFIRMED`
- **Explanation:** 5 test rows have identical feature vectors in the training set. The compared columns uniquely identify training rows, so these are duplicated records, which inflate test metrics through memorization.
- **Recommendation:** Deduplicate records before splitting into train and test sets.
- **Evidence:**
```json
{
  "overlapping_test_rows": 5,
  "test_rows": 95,
  "overlap_ratio": 0.052632,
  "features_compared": 4,
  "train_unique_row_ratio": 1.0,
  "label_agreement_among_matches": 1.0
}
```

### [LEAK-TEMPORAL-OVERLAP] Temporal split overlap: train and test date ranges interleave
- **Severity:** `HIGH` | **Confidence:** `HIGH` | **Category:** `MEASURED_FACT` | **Status:** `CONFIRMED`
- **Explanation:** 4 test rows have 'date' earlier than the latest training timestamp (2024-09-26T00:00:00), confirming non-chronological date overlap.
- **Recommendation:** Use a strict chronological split (TimeSeriesSplit or cutoff date) with no shuffling.
- **Evidence:**
```json
{
  "time_column": "date",
  "train_max_time": "2024-09-26T00:00:00",
  "test_min_time": "2024-09-22T00:00:00",
  "test_rows_before_train_max": 4
}
```

### [LEAK-TEMPORAL-IMPACT] Potential temporal leakage impact from interleaved date ranges
- **Severity:** `HIGH` | **Confidence:** `MEDIUM` | **Category:** `SUSPECTED_PROBLEM` | **Status:** `POTENTIAL`
- **Explanation:** Because train and test timestamps interleave, future-to-past patterns may leak into model predictions depending on temporal autocorrelation and lagged features.
- **Recommendation:** Re-evaluate the model on a strictly forward-in-time holdout window to measure true generalization.
- **Limitations:** Actual performance inflation depends on temporal autocorrelation and feature lag structure.
- **Evidence:**
```json
{
  "time_column": "date",
  "test_rows_before_train_max": 4
}
```

### [TRAIN-SHUFFLE-TIME] Random shuffling used on time-ordered data in train_test_split
- **Severity:** `HIGH` | **Confidence:** `HIGH` | **Category:** `MEASURED_FACT`
- **Explanation:** `train_test_split` shuffles by default. On time-series/temporal data, random splitting leaks future patterns into training.
- **Recommendation:** Use chronological splitting (TimeSeriesSplit or shuffle=False after sorting by time).
- **Evidence:**
```json
{
  "file": "train_model.py",
  "line": 13,
  "shuffle": "default(True)/True"
}
```

## 12. Improvement Recommendations

- **[HIGH] (LEAK-DUP-ROWS):** Deduplicate records before splitting into train and test sets.
- **[HIGH] (LEAK-TEMPORAL-OVERLAP):** Use a strict chronological split (TimeSeriesSplit or cutoff date) with no shuffling.
- **[HIGH] (LEAK-TEMPORAL-IMPACT):** Re-evaluate the model on a strictly forward-in-time holdout window to measure true generalization.
- **[HIGH] (TRAIN-SHUFFLE-TIME):** Use chronological splitting (TimeSeriesSplit or shuffle=False after sorting by time).
- **[MEDIUM] (TRAIN-NO-PIPELINE):** Wrap preprocessing and estimation inside `sklearn.pipeline.Pipeline` / `ColumnTransformer`.
- **[MEDIUM] (REG-BIAS):** Check for distribution shift between train and test, or missing intercept/calibration.

## 13. Audit Limitations

- **Skipped Check `overfitting_diagnostics`:** Requires both train and test/validation scores (via fitted model + splits or predictions with split column).
- **Skipped Check `explainability_audit`:** Fitted model and feature matrix X/y not provided.
- **Skipped Check `robustness_reliability`:** Fitted model and feature matrix X not provided.

## 14. Final Assessment

**Verdict:** FAIL / DO NOT DEPLOY AS-IS: Critical issues or confirmed data leakage detected.
