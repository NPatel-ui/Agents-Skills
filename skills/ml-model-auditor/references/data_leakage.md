# Data Leakage Taxonomy & Detection

## `CONFIRMED` vs `POTENTIAL` Status

ML Model Auditor strictly separates **confirmed** leakage from **potential** leakage:

- **`CONFIRMED`**: Direct, unambiguous structural or code evidence:
  - Exact feature-row hash overlap between `train` and `test`.
  - Entity ID overlap (`--id-columns`) across splits.
  - Cross-split rows identical on all compared columns **when those columns identify training rows** (otherwise `POTENTIAL`, see `dup_confirm_min_unique_ratio`).
  - Group overlap (`--group-column`) across splits.
  - Temporal overlap (`--time-column`): test timestamps earlier than `max(train_time)`.
  - AST static analysis detecting `fit` or `fit_transform` on the full dataset before `train_test_split`, or hyperparameter tuning on test variables.
- **`POTENTIAL`**: Statistical or naming signals requiring domain verification:
  - Rows matching across splits only on low-cardinality columns (may be coincidental).
  - High Pearson/Spearman correlation (correlation ratio for multiclass; capped at `MEDIUM` unless corroborated), high mutual information, or high single-feature tree score (`>= 0.80` / `0.95`).
  - Suspicious column names (`target`, `label`, `future_`, `post_`, `leak`, etc.).

**Rule:** A high correlation alone is **never** marked `CONFIRMED` because legitimate domain predictors (e.g., prior-month balance in credit risk) can correlate strongly with the target without being leakage.
