"""Regression tests for leakage false positives found on real datasets (offline, deterministic)."""

from __future__ import annotations

import re

import numpy as np
import pandas as pd
from sklearn.datasets import load_iris

from auditor.leakage import audit_leakage
from auditor.schema import LeakageStatus, Severity


def _findings(res):
    return [f for chk in res.checks for f in chk.findings]


def _no_severe(findings) -> bool:
    return not any(f.severity in (Severity.CRITICAL, Severity.HIGH) for f in findings)


def test_low_cardinality_collisions_are_potential_not_confirmed() -> None:
    """Titanic-style: few low-cardinality features collide naturally between splits."""
    rng = np.random.default_rng(0)
    n = 2000
    df = pd.DataFrame(
        {
            "a": rng.integers(0, 5, n),
            "b": rng.integers(0, 4, n),
            "c": rng.integers(0, 3, n),
            "d": rng.integers(0, 2, n),
            "target": rng.integers(0, 2, n),
        }
    )
    train, test = df.iloc[:1500], df.iloc[1500:]
    res = audit_leakage(train_df=train, test_df=test, target_col="target")
    findings = _findings(res)
    collision = [f for f in findings if f.id == "LEAK-DUP-COLLISION"]
    assert collision, "expected a POTENTIAL collision finding"
    assert collision[0].status == LeakageStatus.POTENTIAL.value
    assert collision[0].evidence["train_unique_row_ratio"] < 0.99
    assert "label_agreement_among_matches" in collision[0].evidence
    assert not any(f.id == "LEAK-DUP-ROWS" for f in findings)
    assert _no_severe(findings)


def test_true_duplicates_with_identifying_columns_stay_confirmed() -> None:
    rng = np.random.default_rng(1)
    n = 500
    df = pd.DataFrame({"row_id": np.arange(n), "x": rng.normal(size=n), "target": rng.integers(0, 2, n)})
    train = df.iloc[:400]
    test = pd.concat([df.iloc[400:], train.iloc[:20]], ignore_index=True)  # 20 copied rows
    res = audit_leakage(train_df=train, test_df=test, target_col="target")
    dup = [f for f in _findings(res) if f.id == "LEAK-DUP-ROWS"]
    assert dup and dup[0].status == LeakageStatus.CONFIRMED.value
    assert dup[0].evidence["overlapping_test_rows"] == 20


def test_iris_multiclass_strong_legit_feature_is_not_high() -> None:
    """Iris: petal measurements are legitimately strong predictors, not leakage."""
    iris = load_iris(as_frame=True)
    df = iris.frame.rename(columns={"target": "species"})
    train = df.sample(frac=0.7, random_state=0)
    test = df.drop(train.index)
    res = audit_leakage(train_df=train, test_df=test, target_col="species")
    findings = _findings(res)
    assoc = [f for f in findings if f.id == "LEAK-ASSOCIATION"]
    assert all(f.severity == Severity.MEDIUM for f in assoc)
    assert all(f.status == LeakageStatus.POTENTIAL.value for f in assoc)
    assert all(v["association_method"] == "correlation_ratio" for f in assoc for v in f.evidence["features"].values())
    assert _no_severe(findings)


def test_strong_multiclass_feature_capped_at_medium_but_deterministic_feature_is_high() -> None:
    rng = np.random.default_rng(2)
    n = 900
    y = rng.integers(0, 3, n)
    legit = pd.DataFrame({"signal": y * 3.0 + rng.normal(0, 0.8, n), "noise": rng.normal(size=n), "target": y})
    findings = _findings(audit_leakage(train_df=legit, target_col="target", task_type="classification"))
    assoc = [f for f in findings if f.id == "LEAK-ASSOCIATION"]
    assert assoc and assoc[0].severity == Severity.MEDIUM

    leaky = legit.assign(proxy=y * 10.0)  # deterministic function of the target
    findings = _findings(audit_leakage(train_df=leaky, target_col="target", task_type="classification"))
    assoc = [f for f in findings if f.id == "LEAK-ASSOCIATION"]
    assert assoc and assoc[0].severity == Severity.HIGH
    assert assoc[0].evidence["features"]["proxy"]["corroborated_by"]


def test_finding_ids_are_stable_rule_names() -> None:
    """IDs name the rule (not the order of appearance) so they are searchable and suppressible."""
    rng = np.random.default_rng(3)
    df = pd.DataFrame({"x": rng.normal(size=200), "target": rng.integers(0, 2, 200)})
    df["x_leak_copy"] = df["target"] * 1.0
    findings = _findings(audit_leakage(train_df=df, target_col="target"))
    assert findings
    for f in findings:
        assert re.fullmatch(r"[A-Z]+(-[A-Za-z0-9_]+)+", f.id), f.id
        assert not re.search(r"-\d{3}$", f.id), f"order-based ID: {f.id}"


def test_static_analysis_findings_do_not_embed_absolute_paths(tmp_path) -> None:
    script = tmp_path / "train.py"
    script.write_text(
        "from sklearn.preprocessing import StandardScaler\n"
        "from sklearn.model_selection import train_test_split\n"
        "s = StandardScaler()\nX = s.fit_transform(df)\n"
        "a, b = train_test_split(X)\n"
    )
    res = audit_leakage(source_paths=[script])
    files = [f.evidence.get("file") for f in _findings(res) if "file" in f.evidence]
    assert files and all(name == "train.py" for name in files)
    assert str(tmp_path) not in str(files)
