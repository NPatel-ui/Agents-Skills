"""End-to-end AQI time-series regression example with a planted temporal overlap."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from auditor.orchestrator import run_audit


def main() -> None:
    example_dir = Path(__file__).resolve().parent
    rng = np.random.default_rng(42)
    n = 360
    dates = pd.date_range("2024-01-01", periods=n, freq="D")

    temp_c = 20.0 + 10.0 * np.sin(np.linspace(0, 4 * np.pi, n)) + rng.normal(0, 2.0, n)
    humidity = rng.uniform(30.0, 85.0, n)
    wind_kmh = rng.uniform(2.0, 25.0, n)
    aqi = 45.0 + 1.2 * temp_c + 0.3 * humidity - 1.1 * wind_kmh + rng.normal(0, 5.0, n)

    df = pd.DataFrame(
        {
            "date": dates.strftime("%Y-%m-%d"),
            "temp_c": np.round(temp_c, 2),
            "humidity": np.round(humidity, 2),
            "wind_kmh": np.round(wind_kmh, 2),
            "aqi": np.round(aqi, 2),
        }
    )

    # Chronological split with a planted 5-day temporal leakage overlap
    train_df = df.iloc[:270].copy()
    test_df = df.iloc[265:].copy()

    train_csv = example_dir / "aqi_train.csv"
    test_csv = example_dir / "aqi_test.csv"
    train_df.to_csv(train_csv, index=False)
    test_df.to_csv(test_csv, index=False)

    features = ["temp_c", "humidity", "wind_kmh"]
    reg = GradientBoostingRegressor(n_estimators=50, random_state=42)
    reg.fit(train_df[features], train_df["aqi"])

    # Drop 'date' from model features via predictions/audit or pass full df without date to model
    # Here we audit the dataset + leakage with date, and pass predictions CSV for model evaluation
    preds_df = pd.DataFrame(
        {
            "y_true": test_df["aqi"].to_numpy(),
            "y_pred": reg.predict(test_df[features]),
        }
    )

    out_dir = example_dir / "sample_output"
    result = run_audit(
        train_df=train_df,
        test_df=test_df,
        predictions_df=preds_df,
        target_col="aqi",
        task_type="regression",
        time_column="date",
        output_dir=out_dir,
        code_paths=[example_dir / "train_model.py"],
        project_name="aqi-regression-example",
    )
    print(f"Regression example audit complete. Reports saved to: {out_dir}")
    print(f"Executed checks: {len(result.executed_checks)}, Findings: {len(result.all_findings)}")


if __name__ == "__main__":
    main()
