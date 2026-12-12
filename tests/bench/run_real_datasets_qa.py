"""Download and audit California Housing, Iris, and Titanic with clean scikit-learn Pipelines."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.datasets import fetch_california_housing, fetch_openml, load_iris
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from auditor.orchestrator import run_audit


def audit_california_housing() -> None:
    bunch = fetch_california_housing(as_frame=True)
    df = bunch.frame.copy()
    target = "MedHouseVal"
    train_df, test_df = train_test_split(df, test_size=0.2, random_state=42)
    num_cols = [c for c in df.columns if c != target]

    pipe = Pipeline(
        [
            ("imp", SimpleImputer(strategy="median")),
            ("sc", StandardScaler()),
            ("reg", RandomForestRegressor(n_estimators=30, max_depth=8, random_state=42)),
        ]
    )
    pipe.fit(train_df[num_cols], train_df[target])

    res = run_audit(
        train_df=train_df,
        test_df=test_df,
        model=pipe,
        target_col=target,
        task_type="regression",
        output_dir="out/real_california_housing",
        project_name="real_california_housing",
    )
    _print_summary("California Housing", res)


def audit_iris() -> None:
    bunch = load_iris(as_frame=True)
    df = bunch.frame.copy()
    target = "target"
    train_df, test_df = train_test_split(df, test_size=0.2, stratify=df[target], random_state=42)
    num_cols = [c for c in df.columns if c != target]

    pipe = Pipeline(
        [
            ("sc", StandardScaler()),
            ("clf", RandomForestClassifier(n_estimators=30, max_depth=4, random_state=42)),
        ]
    )
    pipe.fit(train_df[num_cols], train_df[target])

    res = run_audit(
        train_df=train_df,
        test_df=test_df,
        model=pipe,
        target_col=target,
        task_type="classification",
        output_dir="out/real_iris",
        project_name="real_iris",
    )
    _print_summary("Iris", res)


def audit_titanic() -> None:
    bunch = fetch_openml("titanic", version=1, as_frame=True, parser="auto")
    df = bunch.frame.copy()
    # Select standard pre-voyage/passenger features (exclude post-voyage 'boat', 'body', 'home.dest', and 'name'/'ticket')
    keep_cols = ["pclass", "sex", "age", "sibsp", "parch", "fare", "embarked", "survived"]
    df = df[keep_cols].copy()
    df["survived"] = df["survived"].astype(int)
    for col in ["sex", "embarked"]:
        df[col] = df[col].astype(str).replace({"nan": np.nan})

    target = "survived"
    train_df, test_df = train_test_split(df, test_size=0.2, stratify=df[target], random_state=42)

    num_cols = ["pclass", "age", "sibsp", "parch", "fare"]
    cat_cols = ["sex", "embarked"]
    preproc = ColumnTransformer(
        [
            ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), num_cols),
            ("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")), ("ohe", OneHotEncoder(handle_unknown="ignore"))]), cat_cols),
        ]
    )
    pipe = Pipeline(
        [
            ("prep", preproc),
            ("clf", RandomForestClassifier(n_estimators=40, max_depth=6, random_state=42)),
        ]
    )
    pipe.fit(train_df[num_cols + cat_cols], train_df[target])

    res = run_audit(
        train_df=train_df,
        test_df=test_df,
        model=pipe,
        target_col=target,
        task_type="classification",
        output_dir="out/real_titanic",
        project_name="real_titanic",
    )
    _print_summary("Titanic", res)


def _print_summary(name: str, res: object) -> None:
    leak_crit_high = [
        f for f in res.all_findings if f.module == "leakage" and f.severity in {"CRITICAL", "HIGH"}
    ]
    print(f"=== {name}: executed={len(res.executed_checks)}, skipped={len(res.skipped_checks)}, "
          f"total_findings={len(res.all_findings)}, leak_crit_high={len(leak_crit_high)} ===")
    for f in leak_crit_high:
        print(f"  [{f.id}] ({f.severity}, {f.status}) {f.title} -> {f.evidence}")


if __name__ == "__main__":
    audit_california_housing()
    audit_iris()
    audit_titanic()
