# Audit Methodology & Threshold Rationale

## Epistemic Categories

Every finding emitted by ML Model Auditor is tagged with one of four epistemic categories:

1. **`MEASURED_FACT`**: Directly observed counts, hashes, AST patterns, or deterministic metrics (e.g., exact duplicate row overlap, missing value ratios, `fit_transform` before `train_test_split`).
2. **`STATISTICAL_OBSERVATION`**: Quantitative patterns subject to sampling or distributional assumptions (e.g., Spearman heteroscedasticity, ECE calibration error, train-validation gap relative to CV std).
3. **`SUSPECTED_PROBLEM`**: Strong heuristic signals that require domain confirmation (e.g., high feature-target correlation, numeric values stored as strings).
4. **`UNVERIFIED_ASSUMPTION`**: Aspects that could not be verified from the supplied artifacts (e.g., no training script provided for AST pipeline review).

## Default Threshold Rationale (`auditor/config.py`)

| Threshold | Default | Rationale |
|---|---|---|
| `missing_warn_ratio` / `missing_high_ratio` | `0.05` / `0.30` | 5% missingness warrants explicit imputation inside a Pipeline; >=30% risks severe bias or unusable features. |
| `imbalance_warn_ratio` / `imbalance_high_ratio` | `3.0` / `10.0` | At >=3:1, accuracy starts diverging from minority recall; at >=10:1, majority-class dummies exceed 90% accuracy. |
| `near_constant_ratio` | `0.99` | Columns where >=99% of non-null values are identical carry minimal variance and risk zero-variance folds. |
| `outlier_method` / `outlier_iqr_k` | `"iqr"` / `1.5` | Tukey's IQR rule (`1.5 * IQR`) is robust to heavy tails unlike mean/std; `zscore` (`k=3.0`) is available via config. |
| `leakage_corr_medium` / `leakage_corr_high` | `0.80` / `0.95` | Flags suspiciously predictive features as `POTENTIAL` leakage; correlation alone never confirms leakage. |
| `overfit_gap_cv_std_multiplier` | `2.0` | Judges train-validation gap relative to fold-to-fold CV variance (`gap > max(0.03, 2 * cv_std)`) rather than an arbitrary cutoff. |
| `baseline_min_lift` | `0.05` | Models failing to beat a `DummyClassifier`/`DummyRegressor` by >=0.05 indicate underfitting or broken features. |
| `fold_variance_threshold` | `0.05` | CV standard deviation >0.05 signals split sensitivity or insufficient sample size. |
| `calibration_bins` | `10` | Standard decile binning for reliability diagrams and Expected Calibration Error (ECE). |
| `suspicious_perfect_score_threshold` | `0.995` | Near-perfect accuracy/F1/ROC-AUC (>=0.995) triggers a `POTENTIAL` leakage/over-optimism warning unless explained by trivial majority-class imbalance. |
| `near_zero_recall_threshold` | `0.05` | Positive-class recall <=5% triggers an explicit `HIGH` finding so silent minority-class failure is never hidden by high accuracy. |
| `min_samples_per_feature` | `20` | Fewer than 20 training rows per feature triggers an `INFORMATIONAL` small-sample warning. |
| `sample_size` | `50000` | Caps expensive pairwise/MI/profiling operations deterministically so 100k+ row audits stay fast locally. |
| `leakage_deterministic_score` | `0.99` | A single feature predicting the target (almost) perfectly is corroborating evidence; only with corroboration (this score or a target-related feature name) does an association finding rise from `MEDIUM` to `HIGH`. A merely strong predictor (e.g. Iris petal width, ~0.96) stays `MEDIUM`. |
| `dup_confirm_min_unique_ratio` | `0.99` | Cross-split row matches are `CONFIRMED` duplicates only when >=99% of training rows are unique on the compared columns, i.e. the columns identify records. With few or low-cardinality columns, matches are `POTENTIAL` collisions (`LEAK-DUP-COLLISION`). |
| `dup_collision_medium_ratio` | `0.05` | Potential collisions affecting >=5% of test rows are `MEDIUM`, otherwise `LOW`. |
| `dup_critical_ratio` / `dup_high_ratio` | `0.10` / `0.03` | Severity of confirmed duplicates scales with the share of test rows affected (>=10% `CRITICAL`, >=3% `HIGH`, else `MEDIUM`); the duplication is a fact either way. |
| `duplicate_row_high_ratio` | `0.05` | Duplicate rows within a dataset are `HIGH` severity at >=5% of rows, otherwise `MEDIUM`. |
| `numeric_string_parse_fraction` | `0.90` | A text column is reported as "numbers stored as strings" when >=90% of non-null values parse as numbers. |
| `ece_warn_threshold` | `0.10` | Expected Calibration Error >=0.10 means predicted probabilities are off by about 10 points on average. |
| `threshold_f1_gain_min` | `0.05` | A different decision threshold is only reported when it improves F1 by >=0.05. The threshold must be chosen on validation data, never the test set. |

Multiclass targets: Pearson/Spearman on arbitrary class codes is meaningless, so association uses the correlation ratio (eta) between each numeric feature and the class labels.
