---
name: ml-model-auditor
description: Audits scikit-learn datasets, training pipelines, and classification or regression model results locally to detect data leakage, overfitting, evaluation mistakes, and data quality issues, generating evidence-based Markdown and JSON reports. Use when the user asks to "audit my model", "check my dataset", "find data leakage", "evaluate my classifier", "evaluate my regressor", "diagnose overfitting", "review my ML pipeline", or "generate a model audit report".
license: MIT
compatibility: Python 3.10+ with pandas, numpy, scikit-learn, scipy, matplotlib, pyyaml (optional openpyxl, pyarrow, shap). Runs 100% locally with no network calls.
---

# ML Model Auditor

A local-first, evidence-based auditing engine for scikit-learn classification and regression projects.

## When to Use

Activate this skill when the user wants to:
- Audit a tabular dataset (`.csv`, `.xlsx`, `.parquet`) for missingness, duplicates, outliers, or class imbalance.
- Detect data leakage (train-test overlap, temporal leakage, group overlap, suspicious features, or preprocessing-before-split in Python code).
- Review an ML training script's splitting, stratification, `Pipeline` usage, and `random_state` hygiene.
- Evaluate classification or regression predictions against dummy baselines, calibration, or residual assumptions.
- Diagnose overfitting, underfitting, feature importance dominance, or perturbation robustness.
- Generate a structured 14-section Markdown + JSON audit report.

## Prerequisites

- **Install first (ask the user before installing anything):** from the skill folder run `pip install .` (or `pip install pandas numpy scikit-learn scipy matplotlib pyyaml`). Check with `python -c "import auditor"`. Do not install packages without the user's permission.
- Python 3.10+ with `ml-model-auditor` dependencies installed (`pandas`, `numpy`, `scikit-learn`, `scipy`, `matplotlib`, `pyyaml`).
- At least one valid input route:
  1. Dataset files (`--train` / `--test` or `--data` with `--split-column`),
  2. Predictions CSV (`--predictions` with `y_true`, `y_pred`, optional `y_proba` / `y_proba_<class>`, optional `split`),
  3. Python API (`auditor.orchestrator.run_audit`), or
  4. Serialized model (`.joblib`/`.pkl`) **only** when the user explicitly accepts the risk with `--allow-unsafe-load`.

## Safety & Integrity Rules (Mandatory)

- **Never overwrite datasets** or modify original input files. Write outputs only to `--output-dir` (default `./audit_output`).
- **Never modify model files.**
- **Never unpickle untrusted models** without explicit user confirmation (`--allow-unsafe-load`); prefer `--predictions` CSV.
- **Never execute untrusted project code.** Code inspection uses Python `ast` static analysis only.
- **Never install dependencies or run destructive commands** without explicit user permission.
- **Never upload data** or make network calls; never expose credentials or environment variables.
- **Never claim an unexecuted check passed** (`executed=false` must never be reported as `passed=true`).
- **Never fabricate metrics.** Report missing inputs and skipped checks honestly.
- **Ask permission before changing the user's project** code or pipelines.

## 9-Step Agent Audit Workflow

1. **Inventory Inputs:** Identify available files (`--train`, `--test`, `--data`, `--predictions`, `--code`, `--model`) and ask for missing critical metadata (`--target`, `--time-column`, `--group-column`, `--id-columns`) if ambiguous.
2. **Validate Safety:** Refuse `.pkl`/`.joblib` loading unless the user explicitly approves `--allow-unsafe-load`; recommend exporting a predictions CSV instead.
3. **Run Full Audit (or Targeted Modules):** Execute `scripts/run_audit.py` with `--output-dir` pointing to a dedicated output folder.
4. **Inspect Schema-Validated JSON:** Read `audit_report.json` to inspect `checks[]`, `metrics{}`, `artifacts[]`, and `limitations[]`.
5. **Verify Leakage Status Carefully:** Distinguish `CONFIRMED` leakage (e.g., exact duplicate rows across splits, AST `fit_transform` before `train_test_split`, temporal/group overlap) from `POTENTIAL` leakage (e.g., high correlation alone). Never present correlation alone as confirmed leakage.
6. **Check Completeness:** Identify every check with `executed: false` and note its `skipped_reason`.
7. **Review Plots & Diagnostics:** Inspect generated PNG plots in `--output-dir` (confusion matrix, ROC/PR, calibration, residuals, Q-Q, learning curve, permutation importance).
8. **Cross-Reference Methodology:** Consult `references/` for threshold rationale and metric interpretation if explaining nuanced findings.
9. **Present Evidence-Based Summary:** Deliver a clear, honest summary to the user separating measured facts, statistical observations, suspected problems, and unverified assumptions, and link to `audit_report.md` and `audit_report.json`.

## Exact Script Commands

All scripts live in `scripts/`, work standalone, and print JSON to stdout:

```bash
# Full end-to-end audit
python scripts/run_audit.py --train train.csv --test test.csv --target target --code train.py --output-dir ./audit_output

# Predictions-only audit (safe, no model unpickling)
python scripts/run_audit.py --predictions preds.csv --task classification --output-dir ./audit_output

# Individual module scripts
python scripts/dataset_audit.py --data train.csv --target target --output-dir ./audit_output
python scripts/leakage_check.py --train train.csv --test test.csv --target target --code train.py
python scripts/training_audit.py --code train.py --has-time-column --is-imbalanced
python scripts/classification_audit.py --predictions preds.csv --output-dir ./audit_output
python scripts/regression_audit.py --predictions preds.csv --n-features 10 --output-dir ./audit_output
python scripts/overfitting_audit.py --train-score 0.96 --val-score 0.78 --baseline-score 0.50 --cv-scores 0.76 0.79 0.80
python scripts/explainability_audit.py --model model.joblib --allow-unsafe-load --data test.csv --target target --output-dir ./audit_output
python scripts/robustness_audit.py --model model.joblib --allow-unsafe-load --data test.csv --target target
python scripts/generate_report.py --input-json ./audit_output/audit_report.json --output-dir ./audit_output
```

## Interpreting Outputs & Explaining to the User

- **Severity (`CRITICAL`, `HIGH`, `MEDIUM`, `LOW`, `INFORMATIONAL`):** Prioritize `CRITICAL` and `HIGH` findings first.
- **Category (`MEASURED_FACT`, `STATISTICAL_OBSERVATION`, `SUSPECTED_PROBLEM`, `UNVERIFIED_ASSUMPTION`):** Always preserve these epistemic distinctions in your explanation.
- **User-Facing Explanation:** Lead with the verdict and critical findings, cite exact numbers from `evidence`, compare model metrics against the dummy baseline, state skipped checks and limitations upfront, and propose concrete next steps without modifying user files unless asked.

## References (Progressive Disclosure)

Load these reference documents on demand for deeper methodology and threshold rationale:
- [references/audit_methodology.md](references/audit_methodology.md) — Epistemic categories, evidence rules, and config threshold justifications.
- [references/data_leakage.md](references/data_leakage.md) — Leakage taxonomy, `CONFIRMED` vs `POTENTIAL` criteria, and AST patterns.
- [references/evaluation_metrics.md](references/evaluation_metrics.md) — Classification/regression metric selection, imbalance, and calibration.
- [references/model_diagnostics.md](references/model_diagnostics.md) — Overfitting vs underfitting relative to CV variance, explainability, and robustness.
- [references/finding_ids.md](references/finding_ids.md) — Stable finding IDs per rule.
- [references/report_guidelines.md](references/report_guidelines.md) — 14-section report structure and incomplete-audit disclosure rules.
