# Evaluation Metrics Reference

## Classification

- **Always compare against `DummyClassifier(strategy="most_frequent")`**: Raw accuracy is meaningless without the majority-class baseline.
- **Imbalanced Targets:** When majority:minority >= 3:1, accuracy rewards predicting the majority class. Prioritize **PR-AUC**, **Macro-F1**, **Balanced Accuracy**, **MCC**, and class-specific **Precision/Recall**.
- **Probability Metrics:** ROC-AUC, PR-AUC, Log Loss, Brier Score, and Expected Calibration Error (ECE) are computed only when `y_proba` is available; otherwise the check is recorded as `executed=false`.

## Regression

- **Scale-Aware Interpretation:** RMSE and MAE are reported alongside `% of target std` and `% of target mean`, plus skill relative to a mean-predictor `DummyRegressor`: `1 - (RMSE / Baseline_RMSE)`.
- **Zero Handling in MAPE:** Zero ground-truth targets cause division-by-zero in MAPE; zero targets are excluded and counted explicitly.
- **Residual Diagnostics:** Checks prediction bias (`mean(y_true - y_pred)`), Spearman heteroscedasticity (`|residual|` vs `y_pred`), Q-Q normality, and extreme standardized residuals (`|z| > 3.5`).
