# ML Model Auditor

A local-first, evidence-based auditing engine and **Agent Skill** (`SKILL.md`) for **scikit-learn** classification and regression projects.

## Problem Statement

Machine learning pipelines frequently fail silently due to data leakage, unstratified or non-chronological splits, misleading accuracy on imbalanced classes, overfitting masked by single train/test metrics, or uncalibrated probabilities. **ML Model Auditor** inspects datasets, training scripts (via static AST analysis), and model predictions/estimators locally—with zero network calls—to produce structured, reproducible Markdown and JSON audit reports.

## Features

- **Dataset Quality Auditor (`auditor/dataset/`):** Missing values, exact duplicate rows, duplicate columns, constant/near-constant columns, infinite values, numeric-as-string dtypes, IQR/z-score outliers, and class imbalance.
- **Data Leakage Detector (`auditor/leakage/`):** Exact train-test row overlap, ID/group overlap, temporal leakage, suspicious feature names, high feature-target correlation/MI/single-feature score (always labeled `POTENTIAL` unless structurally confirmed), and Python `ast` static analysis for `fit`/`fit_transform` before `train_test_split`.
- **Training Process Auditor (`auditor/training/`):** Static AST checks for splitters, `random_state`, `stratify`, `shuffle` on time-ordered data, and `Pipeline`/`ColumnTransformer` usage.
- **Classification & Regression Auditors (`auditor/classification/`, `auditor/regression/`):** Full metric suites compared against `DummyClassifier`/`DummyRegressor` baselines, calibration curves, threshold sweeps, residual diagnostics, heteroscedasticity, Q-Q plots, and scale-aware RMSE/MAE interpretation.
- **Overfitting, Explainability & Robustness (`auditor/diagnostics/`, `auditor/explainability/`, `auditor/robustness/`):** Variance-adjusted train-val gap, subsampled learning curves, permutation vs built-in importance (with explicit non-causality disclaimer, optional `shap`), determinism, noise perturbation sensitivity, and NaN-handling probes.
- **Evidence-Based Reporting (`auditor/reporting/`):** Schema-validated `audit_report.json` and 14-section `audit_report.md` separating `MEASURED_FACT`, `STATISTICAL_OBSERVATION`, `SUSPECTED_PROBLEM`, and `UNVERIFIED_ASSUMPTION`.

## Architecture

```mermaid
flowchart TD
    Inputs["Inputs: CSV/Excel/Parquet, Predictions CSV, Python Code, Estimator"] --> IO["auditor/io.py (Read-Only + Safe Load Guard)"]
    IO --> Orch["auditor/orchestrator.py"]
    Config["auditor/config.py (YAML + Thresholds)"] --> Orch
    Orch --> DS["dataset/"]
    Orch --> LK["leakage/ (Tabular + AST)"]
    Orch --> TR["training/ (AST)"]
    Orch --> CLF["classification/"]
    Orch --> REG["regression/"]
    Orch --> DIAG["diagnostics/"]
    Orch --> EXP["explainability/"]
    Orch --> ROB["robustness/"]
    DS & LK & TR & CLF & REG & DIAG & EXP & ROB --> Schema["auditor/schema.py (AuditResult)"]
    Schema --> Rep["reporting/generator.py"]
    Rep --> Out["audit_report.json + audit_report.md + PNG plots"]
```

## Installation

Requires Python 3.10+.

```bash
pip install -e .
# Optional extras:
pip install -e ".[excel,parquet,shap,dev]"
```

## Usage

### 1. Via Agent Skill (`SKILL.md`)

Place `ml-model-auditor/` in your agent's skills directory. Ask your agent to *"audit my model"*, *"check my dataset for leakage"*, *"evaluate my classifier"*, or *"review my ML pipeline"*. `SKILL.md` complies with the Agent Skills specification (`name: ml-model-auditor` matching the directory name, `description` <= 1024 chars, progressive disclosure to `references/`). No deviations from the core specification.

### 2. Via CLI (`scripts/`)

```bash
# Full audit with train/test CSVs and training script
python scripts/run_audit.py --train train.csv --test test.csv --target churn --code train.py --output-dir ./audit_output

# Safe predictions-only audit (no model unpickling)
python scripts/run_audit.py --predictions preds.csv --task classification --output-dir ./audit_output

# Individual standalone module scripts (all print JSON)
python scripts/dataset_audit.py --data train.csv --target churn
python scripts/leakage_check.py --train train.csv --test test.csv --target churn --code train.py
```

### 3. Via Python API

```python
from auditor.orchestrator import run_audit

result = run_audit(
    train_df=train_df,
    test_df=test_df,
    model=fitted_pipeline,
    target_col="churn",
    task_type="classification",
    output_dir="./audit_output",
)
```

## Input Contract

- **Data files:** `--train` and `--test` (`.csv`, `.xlsx`, `.parquet`), or `--data` with `--split-column`.
- **Predictions CSV:** `--predictions` with `y_true`, `y_pred`, optional `y_proba` (or `y_proba_<class>`), optional `split`.
- **Python API:** `DataFrame`s, arrays, or a fitted scikit-learn estimator/`Pipeline`.
- **Serialized model files (`.joblib`/`.pkl`):** **Refused by default** for security; requires explicit `--allow-unsafe-load`. Prefer `--predictions`.

## Supported Capabilities & Explicit Limitations

- **Supported:** Tabular scikit-learn classification (binary & multiclass) and regression, local CSV/Excel/Parquet, static Python `ast` inspection.
- **Limitations:** Does not train models from scratch, auto-fix user pipelines, audit fairness/drift/deep-learning models, or export HTML/PDF. All checks never modify input files. Unexecuted checks are always marked `executed=false` and never reported as passed.

## Performance Benchmark

A full end-to-end audit (JSON + Markdown + plots) of a **100,000-row** synthetic classification dataset (80k train / 20k test, fitted `LogisticRegression`, default `sample_size=50000`) is checked by `tests/test_acceptance.py`.

| Machine | Python | Time |
|---|---|---|
| Windows laptop (author's machine) | 3.x | 10.96 s |
| Linux x86-64, 1 vCPU | 3.12.3 | 1.4 s |

Timings vary with hardware, installed library versions and plotting; treat them as indicative, not guarantees.

## Sample Report Excerpt

```markdown
## 1. Executive Summary

- **Checks Executed:** 9 | **Checks Skipped:** 0
- **Findings by Severity:** CRITICAL=1, HIGH=1, MEDIUM=8, LOW=3, INFORMATIONAL=0
- **Leakage Status:** 1 CONFIRMED, 3 POTENTIAL
- **Classification Performance (test):** Accuracy=1.0000 (Dummy=0.8900), Macro-F1=1.0000, Balanced Accuracy=1.0000
```

Full sample reports: [classification](examples/classification/sample_output/audit_report.md) (planted post-outcome feature and a scaler fit before the split) and [regression](examples/regression/sample_output/audit_report.md) (time-ordered data split with shuffling).

## Repository Structure

```text
ml-model-auditor/
  SKILL.md, README.md, LICENSE, CHANGELOG.md, CONTRIBUTING.md, pyproject.toml
  scripts/          # 10 standalone argparse CLI wrappers
  auditor/          # Core auditing engine & subpackages
  references/       # Methodology, leakage, metrics, diagnostics, report guidelines, finding IDs
  templates/        # audit_report.md (14-section template)
  examples/         # classification/ and regression/ runnable examples + sample outputs
  tests/            # Unit, integration, and acceptance pytest suite
  tests/bench/      # Scripts that build flawed/clean demo projects for end-to-end checks (see tests/bench/README.md)
  .github/          # CI workflow (Python 3.10-3.12) & issue templates
```

## How Findings Are Classified

- **CONFIRMED** leakage is a measured fact: full-record duplicates across splits, shared IDs or groups, interleaved dates, or `fit_transform` before `train_test_split` found by static analysis.
- **POTENTIAL** leakage is a signal that needs a human check: a strong feature-target association, a suspicious column name, or rows that match across splits only on low-cardinality columns (which can be coincidence). A strong association alone never exceeds MEDIUM severity.
- Every finding carries severity, confidence, evidence, explanation and a recommendation. Finding IDs name the rule (for example `LEAK-DUP-ROWS`); see [references/finding_ids.md](references/finding_ids.md).

## Tested With

Python 3.12 on Linux (full test suite, both examples, and an external test bench of planted problems and clean controls). CI runs Python 3.10, 3.11 and 3.12. Compatibility with specific AI coding agents should be verified in your own environment.

## Configuration & Thresholds

All thresholds live in `AuditConfig` (`auditor/config.py`) and can be overridden via `--config config.yaml`. See [references/audit_methodology.md](references/audit_methodology.md) for the rationale behind every default.

## Contributing & License

See [CONTRIBUTING.md](CONTRIBUTING.md). Licensed under the [MIT License](LICENSE).

## Roadmap

- Native XGBoost / LightGBM / CatBoost support
- Group fairness & slice disparity metrics
- Covariate & concept drift detection
- Dedicated time-series forecasting diagnostics
- PyPI packaging & optional HTML/PDF export
