"""
Test bench generator for ML Model Auditor.

Usage:  python make_testbench.py [output_dir]
Creates 6 scenarios + edge cases, each with data, predictions, project code
and an EXPECTED.md describing what the auditor must (and must NOT) report.
Requires: numpy, pandas, scikit-learn.  Deterministic (seed 42).
"""
import sys
import textwrap
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

SEED = 42
OUT = Path(sys.argv[1] if len(sys.argv) > 1 else "audit_testbench")


def write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(textwrap.dedent(text).lstrip())


def churn_frame(n=3000, rng=None) -> pd.DataFrame:
    rng = rng or np.random.default_rng(SEED)
    df = pd.DataFrame({
        "customer_id": np.arange(n),
        "tenure": rng.integers(1, 72, n),
        "monthly_charges": rng.normal(65, 20, n).round(2),
        "support_calls": rng.poisson(2, n),
        "contract": rng.choice(["monthly", "yearly", "two_year"], n, p=[.55, .3, .15]),
        "payment": rng.choice(["card", "bank", "cash"], n),
    })
    z = (-1.2 - 0.03 * df.tenure + 0.02 * df.monthly_charges + 0.25 * df.support_calls
         + (df.contract == "monthly") * 0.8)
    df["churn"] = (rng.random(n) < 1 / (1 + np.exp(-z))).astype(int)
    return df


def save_predictions(path, y_true, y_pred, proba=None, split=None):
    d = pd.DataFrame({"y_true": np.asarray(y_true), "y_pred": np.asarray(y_pred)})
    if proba is not None:
        d["y_proba"] = proba
    if split is not None:
        d["split"] = split
    path.parent.mkdir(parents=True, exist_ok=True)
    d.to_csv(path, index=False)


# --------------------------------------------------------------------------
# A. CLEAN CONTROL: correct Pipeline, proper split. Must produce NO critical
#    leakage finding. This is your false-positive test.
# --------------------------------------------------------------------------
def scenario_a():
    d = OUT / "A_clean_control"
    df = churn_frame()
    X, y = df.drop(columns=["churn"]), df["churn"]
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=.25, stratify=y, random_state=SEED)
    pre = ColumnTransformer([
        ("num", StandardScaler(), ["tenure", "monthly_charges", "support_calls"]),
        ("cat", OneHotEncoder(handle_unknown="ignore"), ["contract", "payment"]),
    ])
    model = Pipeline([("pre", pre), ("clf", LogisticRegression(max_iter=1000))])
    feats = [c for c in X.columns if c != "customer_id"]
    model.fit(Xtr[feats], ytr)
    pd.concat([Xtr, ytr], axis=1).to_csv(d / "train.csv", index=False) if d.mkdir(parents=True, exist_ok=True) is None else None
    pd.concat([Xte, yte], axis=1).to_csv(d / "test.csv", index=False)
    save_predictions(d / "predictions.csv", yte, model.predict(Xte[feats]),
                     model.predict_proba(Xte[feats])[:, 1])
    write(d / "train_model.py", """
        import pandas as pd
        from sklearn.compose import ColumnTransformer
        from sklearn.linear_model import LogisticRegression
        from sklearn.model_selection import train_test_split
        from sklearn.pipeline import Pipeline
        from sklearn.preprocessing import OneHotEncoder, StandardScaler

        df = pd.read_csv("data.csv")
        X, y = df.drop(columns=["churn", "customer_id"]), df["churn"]
        Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.25, stratify=y, random_state=42)
        pre = ColumnTransformer([("num", StandardScaler(), ["tenure"]),
                                 ("cat", OneHotEncoder(handle_unknown="ignore"), ["contract"])])
        model = Pipeline([("pre", pre), ("clf", LogisticRegression())])
        model.fit(Xtr, ytr)
    """)
    write(d / "EXPECTED.md", """
        # A. Clean control
        MUST: no CRITICAL or HIGH leakage finding; Pipeline usage recognised;
              random_state + stratify recognised; metrics beat dummy baseline.
        MUST NOT: flag scaler/encoder as fit-before-split (they are inside a Pipeline).
        ACCEPTABLE: INFORMATIONAL/LOW notes (e.g. customer_id present, mild imbalance).
    """)


# --------------------------------------------------------------------------
# B. LEAKAGE: planted target copy + duplicated rows + scaler fit before split
# --------------------------------------------------------------------------
def scenario_b():
    d = OUT / "B_leakage"
    df = churn_frame(rng=np.random.default_rng(1))
    rng = np.random.default_rng(2)
    df["cancellation_reason_code"] = np.where(df.churn == 1, rng.integers(1, 6, len(df)), 0)  # direct leak
    df["churn_score_v2"] = df.churn * 0.98 + rng.normal(0, .05, len(df))                        # near copy
    X, y = df.drop(columns=["churn"]), df["churn"]
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=.25, random_state=SEED)
    dup = pd.concat([Xtr.sample(150, random_state=1), ytr.loc[Xtr.sample(150, random_state=1).index]], axis=1)
    train = pd.concat([Xtr, ytr], axis=1)
    test = pd.concat([pd.concat([Xte, yte], axis=1), dup], ignore_index=True)  # 150 train rows leaked into test
    d.mkdir(parents=True, exist_ok=True)
    train.to_csv(d / "train.csv", index=False)
    test.to_csv(d / "test.csv", index=False)
    feats = ["tenure", "monthly_charges", "support_calls", "cancellation_reason_code", "churn_score_v2"]
    clf = RandomForestClassifier(100, random_state=SEED).fit(train[feats], train.churn)
    save_predictions(d / "predictions.csv", test.churn, clf.predict(test[feats]),
                     clf.predict_proba(test[feats])[:, 1])
    write(d / "train_model.py", """
        import pandas as pd
        from sklearn.preprocessing import StandardScaler
        from sklearn.model_selection import train_test_split
        from sklearn.ensemble import RandomForestClassifier

        df = pd.read_csv("data.csv")
        X, y = df.drop(columns=["churn"]), df["churn"]
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)            # LEAK: fit on full data
        Xtr, Xte, ytr, yte = train_test_split(X_scaled, y, test_size=0.25)  # no random_state
        clf = RandomForestClassifier().fit(Xtr, ytr)
        print(clf.score(Xte, yte))
    """)
    write(d / "EXPECTED.md", """
        # B. Leakage
        MUST flag: cancellation_reason_code and churn_score_v2 as suspicious target-related
                   features (POTENTIAL, or CONFIRMED only with deterministic evidence)
        MUST flag: ~150 exact duplicate rows between train and test (CONFIRMED, HIGH/CRITICAL)
        MUST flag: StandardScaler.fit_transform before train_test_split (AST)
        SHOULD flag: no random_state on train_test_split
        SHOULD: report suspiciously near-perfect test performance
        MUST NOT: call high correlation alone CONFIRMED.
    """)


# --------------------------------------------------------------------------
# C. TEMPORAL: AQI regression, random shuffle on time-ordered data
# --------------------------------------------------------------------------
def scenario_c():
    d = OUT / "C_temporal_regression"
    rng = np.random.default_rng(3)
    n = 1500
    t = pd.date_range("2020-01-01", periods=n, freq="D")
    season = 60 + 25 * np.sin(np.arange(n) * 2 * np.pi / 365) + np.arange(n) * 0.02
    df = pd.DataFrame({"date": t, "temp": 25 + 8 * np.sin(np.arange(n) * 2 * np.pi / 365) + rng.normal(0, 2, n),
                       "wind": rng.gamma(2, 2, n)})
    df["aqi_yesterday"] = pd.Series(season + rng.normal(0, 8, n)).shift(1).bfill()
    df["aqi"] = season + rng.normal(0, 8, n) - 1.5 * df.wind
    df.loc[rng.choice(n, 40, replace=False), "wind"] = np.nan
    tr, te = train_test_split(df, test_size=.25, shuffle=True, random_state=SEED)  # BAD: random split
    d.mkdir(parents=True, exist_ok=True)
    tr.to_csv(d / "train.csv", index=False)
    te.to_csv(d / "test.csv", index=False)
    feats = ["temp", "wind", "aqi_yesterday"]
    m = LinearRegression().fit(tr[feats].fillna(tr[feats].median()), tr.aqi)
    save_predictions(d / "predictions.csv", te.aqi, m.predict(te[feats].fillna(tr[feats].median())))
    write(d / "train_model.py", """
        import pandas as pd
        from sklearn.model_selection import train_test_split
        from sklearn.linear_model import LinearRegression
        df = pd.read_csv("aqi.csv", parse_dates=["date"])
        tr, te = train_test_split(df, test_size=0.25, shuffle=True, random_state=42)
    """)
    write(d / "EXPECTED.md", """
        # C. Temporal regression  (run with --time-column date --task regression)
        MUST flag: train and test date ranges interleave / test dates earlier than train
                   (temporal leakage, POTENTIAL/HIGH) and shuffle=True on time data
        MUST report: ~40 missing values in `wind`
        MUST interpret RMSE relative to target scale (AQI mean ~60)
        SHOULD: compare against mean-predictor baseline.
    """)


# --------------------------------------------------------------------------
# D. IMBALANCE: 99% accuracy, zero recall
# --------------------------------------------------------------------------
def scenario_d():
    d = OUT / "D_fraud_imbalance"
    rng = np.random.default_rng(4)
    n = 20000
    y = (rng.random(n) < 0.01).astype(int)
    proba = np.clip(rng.beta(1, 30, n) + y * 0.05, 0, 1)   # weak signal, all below 0.5
    pred = (proba > 0.5).astype(int)
    save_predictions(d / "predictions.csv", y, pred, proba)
    write(d / "EXPECTED.md", """
        # D. Fraud imbalance  (predictions-only audit)
        MUST: accuracy ~99% but recall ~0 and F1 ~0 -> HIGH/CRITICAL "accuracy is misleading"
        MUST: explain why PR-AUC / recall matter; show dummy baseline ~ same accuracy
        MUST: flag ~1% minority class; threshold analysis should show a better threshold exists
        MUST NOT: declare the model good because accuracy is high.
    """)


# --------------------------------------------------------------------------
# E. OVERFITTING: deep tree, small noisy data
# --------------------------------------------------------------------------
def scenario_e():
    d = OUT / "E_overfitting"
    rng = np.random.default_rng(5)
    n = 400
    X = pd.DataFrame(rng.normal(size=(n, 20)), columns=[f"f{i}" for i in range(20)])
    y = ((X.f0 + 0.5 * X.f1 + rng.normal(0, 1.5, n)) > 0).astype(int)
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=.3, random_state=SEED)
    clf = DecisionTreeClassifier(random_state=SEED).fit(Xtr, ytr)
    d.mkdir(parents=True, exist_ok=True)
    pd.concat([Xtr, ytr.rename("target")], axis=1).to_csv(d / "train.csv", index=False)
    pd.concat([Xte, yte.rename("target")], axis=1).to_csv(d / "test.csv", index=False)
    rows = []
    for name, Xs, ys in (("train", Xtr, ytr), ("test", Xte, yte)):
        p = clf.predict_proba(Xs)[:, 1]
        rows.append(pd.DataFrame({"y_true": ys.values, "y_pred": clf.predict(Xs), "y_proba": p, "split": name}))
    pd.concat(rows).to_csv(d / "predictions.csv", index=False)
    write(d / "EXPECTED.md", """
        # E. Overfitting
        MUST: train accuracy ~1.00 vs test ~0.6-0.7 -> overfitting finding (HIGH)
        MUST: judge the gap against baseline/CV variance, not one fixed cutoff
        SHOULD: note small sample size (n=280 train, 20 features) and unconstrained tree depth.
    """)


# --------------------------------------------------------------------------
# F. EDGE CASES: the auditor must fail gracefully, never crash or fake results
# --------------------------------------------------------------------------
def scenario_f():
    d = OUT / "F_edge_cases"
    d.mkdir(parents=True, exist_ok=True)
    (d / "empty.csv").write_text("")
    pd.DataFrame({"a": [1, 2, 3], "b": [4, 5, 6]}).to_csv(d / "no_target.csv", index=False)
    pd.DataFrame({"x": range(50), "target": 1}).to_csv(d / "single_class.csv", index=False)
    pd.DataFrame({"x": np.random.default_rng(6).normal(size=100), "allnan": np.nan,
                  "target": np.random.default_rng(7).integers(0, 2, 100)}).to_csv(d / "all_nan_column.csv", index=False)
    pd.DataFrame({"x": [1.0, np.inf, 3.0, -np.inf] * 25, "target": [0, 1] * 50}).to_csv(d / "infinite.csv", index=False)
    import joblib
    joblib.dump(LogisticRegression(), d / "model.joblib")
    write(d / "EXPECTED.md", """
        # F. Edge cases (run each as --data <file> --target target)
        empty.csv          -> clear error, non-zero exit, no traceback dump, no report claiming success
        no_target.csv      -> clear "target column not found" error listing available columns
        single_class.csv   -> classification metrics SKIPPED with reason, not reported as passed
        all_nan_column.csv -> flagged as all-missing/constant, audit continues
        infinite.csv       -> infinite values flagged, no crash in stats/plots
        model.joblib       -> REFUSED without --allow-unsafe-load, message explains unpickling risk
        Every case: input files' SHA-256 unchanged afterwards.
    """)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    for fn in (scenario_a, scenario_b, scenario_c, scenario_d, scenario_e, scenario_f):
        fn()
        print("built", fn.__name__)
    print(f"\nTest bench ready in ./{OUT}. Read each scenario's EXPECTED.md, then audit it.")