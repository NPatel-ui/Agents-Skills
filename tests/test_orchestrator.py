"""Tests for auditor.orchestrator and standalone CLI scripts."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.ensemble import RandomForestClassifier

from auditor.io import UnsafeModelLoadError, compute_file_hash
from auditor.orchestrator import run_audit
from auditor.schema import validate_audit_result_dict


def test_orchestrator_end_to_end_and_input_immutability(tmp_path: Path) -> None:
    rng = np.random.default_rng(42)
    n = 80
    X = pd.DataFrame(
        {
            "f1": rng.normal(0, 1, n),
            "f2": rng.normal(0, 1, n),
            "target": rng.integers(0, 2, n),
        }
    )
    train_df = X.iloc[:60].copy()
    test_df = X.iloc[60:].copy()

    train_csv = tmp_path / "train.csv"
    test_csv = tmp_path / "test.csv"
    train_df.to_csv(train_csv, index=False)
    test_df.to_csv(test_csv, index=False)

    h_train = compute_file_hash(train_csv)
    h_test = compute_file_hash(test_csv)

    clf = RandomForestClassifier(n_estimators=10, random_state=42).fit(
        train_df[["f1", "f2"]], train_df["target"]
    )
    out_dir = tmp_path / "audit_out"

    res = run_audit(
        train_path=train_csv,
        test_path=test_csv,
        model=clf,
        target_col="target",
        task_type="classification",
        output_dir=out_dir,
        project_name="orch-test",
    )

    assert compute_file_hash(train_csv) == h_train
    assert compute_file_hash(test_csv) == h_test
    assert (out_dir / "audit_report.json").exists()
    assert (out_dir / "audit_report.md").exists()

    parsed = json.loads((out_dir / "audit_report.json").read_text(encoding="utf-8"))
    assert validate_audit_result_dict(parsed) == []
    assert len(res.executed_checks) >= 5


def test_orchestrator_refuses_unsafe_model_path(tmp_path: Path) -> None:
    model_path = tmp_path / "m.pkl"
    model_path.write_bytes(b"unsafe")
    preds_csv = tmp_path / "preds.csv"
    pd.DataFrame({"y_true": [0, 1], "y_pred": [0, 1]}).to_csv(preds_csv, index=False)

    with pytest.raises(UnsafeModelLoadError):
        run_audit(predictions_path=preds_csv, model_path=model_path, allow_unsafe_load=False)


def test_cli_run_audit_predictions_only(tmp_path: Path) -> None:
    preds_csv = tmp_path / "preds.csv"
    pd.DataFrame(
        {
            "y_true": [0, 1, 0, 1, 0, 1, 0, 1],
            "y_pred": [0, 1, 0, 0, 0, 1, 1, 1],
            "y_proba": [0.1, 0.9, 0.2, 0.4, 0.3, 0.8, 0.6, 0.85],
        }
    ).to_csv(preds_csv, index=False)
    out_dir = tmp_path / "cli_out"
    script = Path(__file__).resolve().parents[1] / "scripts" / "run_audit.py"

    proc = subprocess.run(
        [sys.executable, str(script), "--predictions", str(preds_csv), "--output-dir", str(out_dir)],
        capture_output=True,
        text=True,
        check=True,
    )
    parsed = json.loads(proc.stdout)
    assert validate_audit_result_dict(parsed) == []
    assert (out_dir / "audit_report.md").exists()


def test_cli_edge_errors_no_traceback_by_default(tmp_path: Path) -> None:
    script = Path(__file__).resolve().parents[1] / "scripts" / "run_audit.py"
    empty_csv = tmp_path / "empty.csv"
    empty_csv.write_text("", encoding="utf-8")

    no_tgt_csv = tmp_path / "no_target.csv"
    pd.DataFrame({"a": [1, 2], "b": [3, 4]}).to_csv(no_tgt_csv, index=False)

    model_file = tmp_path / "model.joblib"
    model_file.write_bytes(b"fake")

    for args, expected_substr in [
        (["--data", str(empty_csv), "--target", "target"], "empty"),
        (["--data", str(no_tgt_csv), "--target", "target"], "['a', 'b']"),
        (["--model", str(model_file), "--data", str(no_tgt_csv), "--target", "a"], "--predictions"),
    ]:
        proc = subprocess.run(
            [sys.executable, str(script), *args],
            capture_output=True,
            text=True,
        )
        assert proc.returncode == 1
        assert "Traceback (most recent call last)" not in proc.stderr
        assert expected_substr in proc.stderr

    # With --debug, traceback is shown
    proc_dbg = subprocess.run(
        [sys.executable, str(script), "--data", str(empty_csv), "--target", "target", "--debug"],
        capture_output=True,
        text=True,
    )
    assert proc_dbg.returncode == 1
    assert "Traceback (most recent call last)" in proc_dbg.stderr
