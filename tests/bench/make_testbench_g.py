"""Generate Scenario G: fitted sklearn Pipelines (with & without predict_proba) + string categoricals."""

from __future__ import annotations

import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import LinearSVC


def build_scenario_g(base_dir: str | Path = "audit_testbench") -> Path:
    """Create train.csv, test.csv, pipeline_proba.joblib, and pipeline_no_proba.joblib."""
    out = Path(base_dir)
    out.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(42)
    n = 400
    regions = rng.choice(["north", "south", "east", "west"], size=n)
    plans = rng.choice(["basic", "pro", "enterprise"], size=n)
    tenure = rng.integers(1, 60, size=n).astype(float)
    spend = rng.normal(80.0, 25.0, size=n).clip(10.0, 250.0)
    # Inject a few missing values to test Pipeline imputation
    tenure[rng.random(n) < 0.03] = np.nan

    logit = -1.2 + 0.04 * np.nan_to_num(tenure, nan=30.0) - 0.015 * spend + np.where(plans == "enterprise", 0.8, -0.3)
    prob = 1.0 / (1.0 + np.exp(-logit))
    target = (rng.random(n) < prob).astype(int)

    df = pd.DataFrame(
        {
            "region": regions,
            "plan": plans,
            "tenure": tenure,
            "spend": np.round(spend, 2),
            "target": target,
        }
    )

    train_df, test_df = train_test_split(df, test_size=0.25, stratify=df["target"], random_state=42)
    train_df.to_csv(out / "train.csv", index=False)
    test_df.to_csv(out / "test.csv", index=False)

    num_cols = ["tenure", "spend"]
    cat_cols = ["region", "plan"]

    def make_preproc() -> ColumnTransformer:
        return ColumnTransformer(
            transformers=[
                ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), num_cols),
                ("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")), ("ohe", OneHotEncoder(handle_unknown="ignore"))]), cat_cols),
            ]
        )

    X_train = train_df.drop(columns=["target"])
    y_train = train_df["target"]

    pipe_proba = Pipeline(
        [
            ("prep", make_preproc()),
            ("clf", RandomForestClassifier(n_estimators=30, max_depth=6, random_state=42)),
        ]
    )
    pipe_proba.fit(X_train, y_train)
    joblib.dump(pipe_proba, out / "pipeline_proba.joblib")

    pipe_no_proba = Pipeline(
        [
            ("prep", make_preproc()),
            ("clf", LinearSVC(random_state=42)),
        ]
    )
    pipe_no_proba.fit(X_train, y_train)
    joblib.dump(pipe_no_proba, out / "pipeline_no_proba.joblib")

    print(f"Scenario G generated in {out}")
    return out


if __name__ == "__main__":
    target_dir = sys.argv[1] if len(sys.argv) > 1 else "audit_testbench"
    build_scenario_g(target_dir)
