"""Tests for auditor.robustness."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from auditor.robustness import audit_robustness


def test_robustness_determinism_and_nan_failure() -> None:
    rng = np.random.default_rng(42)
    X = pd.DataFrame({"a": rng.normal(0, 1, 50), "b": rng.normal(0, 1, 50)})
    y = (X["a"] + X["b"] > 0).astype(int)
    clf = LogisticRegression().fit(X, y)

    res = audit_robustness(clf, X, task_type="classification")
    assert res.checks[0].executed is True
    assert res.metrics["deterministic"] is True
    assert res.metrics["handles_missing_inputs"] is False
    assert any("missing (NaN)" in f.title for f in res.checks[0].findings)
