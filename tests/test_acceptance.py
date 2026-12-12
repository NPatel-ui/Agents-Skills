"""Measurable acceptance tests: planted leak detection, 100k-row budget, and input immutability."""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from auditor.config import AuditConfig
from auditor.io import compute_file_hash
from auditor.orchestrator import run_audit
from auditor.schema import validate_audit_result_dict


def test_acceptance_planted_leak_and_100k_budget_and_immutability(tmp_path: Path) -> None:
    rng = np.random.default_rng(42)
    n_total = 100_000
    y = rng.integers(0, 2, size=n_total)
    df = pd.DataFrame(
        {
            "f1": rng.normal(0, 1, size=n_total),
            "f2": rng.normal(0, 1, size=n_total),
            "f3": rng.normal(0, 1, size=n_total),
            "planted_leak": y.astype(float) * 10.0 + rng.normal(0, 0.05, size=n_total),
            "target": y,
        }
    )
    train_df = df.iloc[:80_000].copy()
    test_df = df.iloc[80_000:].copy()

    train_csv = tmp_path / "train_100k.csv"
    test_csv = tmp_path / "test_100k.csv"
    train_df.to_csv(train_csv, index=False)
    test_df.to_csv(test_csv, index=False)

    h_train_before = compute_file_hash(train_csv)
    h_test_before = compute_file_hash(test_csv)

    model = LogisticRegression(max_iter=200, random_state=42).fit(
        train_df[["f1", "f2", "f3", "planted_leak"]], train_df["target"]
    )
    out_dir = tmp_path / "audit_100k"

    t0 = time.perf_counter()
    result = run_audit(
        train_path=train_csv,
        test_path=test_csv,
        model=model,
        target_col="target",
        task_type="classification",
        config=AuditConfig(),  # default sample_size=50000
        output_dir=out_dir,
        project_name="acceptance-100k",
    )
    elapsed = time.perf_counter() - t0

    # 1. Input files completely untouched
    assert compute_file_hash(train_csv) == h_train_before
    assert compute_file_hash(test_csv) == h_test_before

    # 2. Planted leakage feature flagged
    leak_findings = [f for f in result.all_findings if f.module == "leakage"]
    assert any("planted_leak" in json.dumps(f.evidence) for f in leak_findings)

    # 3. Valid JSON against schema
    parsed = json.loads((out_dir / "audit_report.json").read_text(encoding="utf-8"))
    assert validate_audit_result_dict(parsed) == []

    # 4. Finishes well within a 60-second local budget on default sampling
    assert elapsed < 60.0, f"100k-row audit took {elapsed:.2f}s (exceeded 60s budget)"
    print(f"100k-row audit completed in {elapsed:.2f}s")
