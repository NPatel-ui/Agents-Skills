"""End-to-end churn classification example with a planted leakage feature."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from auditor.orchestrator import run_audit


def main() -> None:
    example_dir = Path(__file__).resolve().parent
    rng = np.random.default_rng(42)
    n = 400

    tenure_months = rng.integers(1, 60, size=n)
    monthly_spend = rng.normal(70.0, 20.0, size=n).clip(15.0, 200.0)
    support_tickets = rng.poisson(1.5, size=n)
    logit = -1.8 + 0.45 * support_tickets - 0.03 * tenure_months
    prob = 1.0 / (1.0 + np.exp(-logit))
    churn = (rng.random(n) < prob).astype(int)

    # Planted leakage feature: post-churn cancellation fee recorded after churn
    post_churn_fee = np.where(churn == 1, rng.normal(50.0, 2.0, size=n), rng.normal(0.0, 0.5, size=n))

    df = pd.DataFrame(
        {
            "customer_id": np.arange(1000, 1000 + n),
            "tenure_months": tenure_months,
            "monthly_spend": np.round(monthly_spend, 2),
            "support_tickets": support_tickets,
            "post_churn_fee": np.round(post_churn_fee, 2),
            "churn": churn,
        }
    )

    train_df, test_df = train_test_split(df, test_size=0.25, stratify=df["churn"], random_state=42)
    train_csv = example_dir / "churn_train.csv"
    test_csv = example_dir / "churn_test.csv"
    train_df.to_csv(train_csv, index=False)
    test_df.to_csv(test_csv, index=False)

    features = ["tenure_months", "monthly_spend", "support_tickets", "post_churn_fee"]
    clf = RandomForestClassifier(n_estimators=50, random_state=42)
    clf.fit(train_df[features], train_df["churn"])

    out_dir = example_dir / "sample_output"
    result = run_audit(
        train_df=train_df,
        test_df=test_df,
        model=clf,
        target_col="churn",
        task_type="classification",
        id_columns=["customer_id"],
        positive_label=1,
        output_dir=out_dir,
        code_paths=[example_dir / "train_model.py"],
        project_name="churn-classification-example",
    )
    print(f"Classification example audit complete. Reports saved to: {out_dir}")
    print(f"Executed checks: {len(result.executed_checks)}, Findings: {len(result.all_findings)}")


if __name__ == "__main__":
    main()
