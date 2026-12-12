# Classification Example: Customer Churn (with Planted Leakage)

This example generates a synthetic customer churn dataset (`churn_train.csv`, `churn_test.csv`) containing a planted post-outcome leakage feature (`post_churn_fee`), trains a `RandomForestClassifier`, and runs the full ML Model Auditor pipeline.

## Run

```bash
python examples/classification/run_example.py
```

Outputs are written to `examples/classification/sample_output/audit_report.md` and `audit_report.json`.
