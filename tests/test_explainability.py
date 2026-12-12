"""Tests for auditor.explainability."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier

from auditor.explainability import audit_explainability


def test_explainability_dominant_feature_and_plot(tmp_path: Path) -> None:
    rng = np.random.default_rng(42)
    X = pd.DataFrame(
        {
            "signal": rng.normal(0, 1, size=100),
            "noise1": rng.normal(0, 1, size=100),
            "noise2": rng.normal(0, 1, size=100),
        }
    )
    y = (X["signal"] > 0).astype(int)
    clf = RandomForestClassifier(n_estimators=15, random_state=42).fit(X, y)

    res = audit_explainability(clf, X, y, output_dir=tmp_path)
    assert res.checks[0].executed is True
    assert "causality_disclaimer" in res.metrics
    assert any("dominates" in f.title.lower() for f in res.checks[0].findings)
    assert len(res.artifacts) == 1
