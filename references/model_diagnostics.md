# Model Diagnostics: Overfitting, Explainability & Robustness

## Overfitting & Underfitting

- **Overfitting:** Assessed via `train_score - val_score > max(overfit_min_gap, 2.0 * cv_std)`. Using CV standard deviation avoids false alarms on noisy small datasets.
- **Underfitting:** Both train and validation scores fail to beat the dummy baseline by `baseline_min_lift` (`0.05`).
- **Learning Curves:** Generated on a deterministic subsample (up to 2,000 rows, 3-fold CV) when a fitted model and training data are available.

## Explainability

- Computes **Permutation Importance** (model-agnostic, deterministic seed) and compares against built-in `feature_importances_` or `abs(coef_)` when available.
- **Causality Disclaimer:** Feature importance measures predictive association with the model's outputs, **never** causal effect in the real world.
- Optional `shap` integration is guarded behind `try/except ImportError`.

## Robustness & Reliability

- **Determinism:** Verifies identical outputs across repeated `model.predict(X)` calls.
- **Noise Sensitivity:** Perturbs numeric features by `0.01 * std` Gaussian noise and measures prediction flip rate (classification) or normalized RMSE shift (regression).
- **Missing Input Probe:** Tests whether `model.predict()` handles a single `NaN` gracefully or raises an exception.
