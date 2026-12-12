# Regression Example: Air Quality Index (with Planted Temporal Overlap)

This example generates an AQI-style daily time-series dataset (`aqi_train.csv`, `aqi_test.csv`) with a chronological split that includes a planted 5-day temporal overlap, trains a `GradientBoostingRegressor`, and runs the ML Model Auditor.

## Run

```bash
python examples/regression/run_example.py
```

Outputs are written to `examples/regression/sample_output/audit_report.md` and `audit_report.json`.
