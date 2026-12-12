---
name: ml-model-auditor
description: Audits scikit-learn datasets, training pipelines, and classification or regression model results locally to investigate data leakage, overfitting, evaluation mistakes, and data quality issues, producing evidence-based Markdown and JSON reports. Use when a user asks to audit a model, inspect a dataset, investigate leakage, evaluate a classifier or regressor, diagnose overfitting, review an ML pipeline, or explain an audit report.
license: MIT
compatibility: Python 3.10+ with pandas, numpy, scikit-learn, scipy, matplotlib, and pyyaml. Optional dependencies include openpyxl, pyarrow, and shap.
---

# ML Model Auditor

A local-first, evidence-based auditing engine for scikit-learn classification and regression projects.

## When to use

Activate this skill when the user wants to:
- Audit a tabular dataset for missing values, duplicates, outliers, or class imbalance.
- Investigate train/test overlap, temporal leakage, group overlap, suspicious features, or preprocessing order.
- Review a Python ML training script's splitting, stratification, pipeline usage, and random-state handling.
- Evaluate classification or regression predictions against baselines and relevant diagnostics.
- Investigate overfitting, feature importance, or robustness signals.
- Generate or explain a structured Markdown and JSON audit report.

## Prerequisites

- Python 3.10 or newer.
- Install this package and its dependencies in the Python environment that will run the auditor. From the repository/skill root (the directory containing `pyproject.toml`), use `python -m pip install .`. Install optional extras such as `.[excel]`, `.[parquet]`, or `.[shap]` only when required.
- Verify installation with `python -c "import auditor"`.
- Do not install packages without the user's permission.
- The user must provide at least one supported input route: dataset files, a predictions CSV, Python API inputs, or a trusted serialized estimator when the user explicitly accepts the deserialization risk.

## Safety and integrity rules

- Never overwrite datasets or modify original input files.
- Write generated files only to the requested output directory.
- Never load an untrusted pickle/joblib model. These formats can execute code during deserialization. Prefer predictions CSV input.
- Use an explicit unsafe-loading option only after the user understands and accepts the risk.
- Never execute the user's training script as part of static code inspection.
- Never install dependencies, run destructive commands, or change project files without permission.
- Keep data local. Do not upload datasets or expose credentials or environment variables.
- Never claim an unexecuted check passed.
- Never fabricate metrics. Report unavailable inputs and skipped checks honestly.
- Ask before changing the user's project or pipeline.

## Workflow

1. **Inspect inputs.** Identify available datasets, predictions, training code, and model artifacts. Ask for essential missing metadata such as target, time, group, or ID columns when needed.
2. **Validate safety.** Prefer predictions CSV input. Do not deserialize untrusted model files.
3. **Check the installed command.** Run `ml-audit --help` to see the options available in the installed version.
4. **Run the audit.** Use a dedicated output directory. Example:

   ```bash
   ml-audit --train train.csv --test test.csv --target target --code train.py --output-dir ./audit_output
   ```

   Predictions-only example:

   ```bash
   ml-audit --predictions preds.csv --task classification --output-dir ./audit_output
   ```

5. **Inspect outputs.** Read the generated Markdown and JSON reports. Review whether each check executed and note its skipped reason when it did not.
6. **Interpret leakage carefully.** Separate structurally confirmed leakage from potential signals such as correlation or suspicious feature names.
7. **Review diagnostics.** Inspect generated plots when available and relevant.
8. **Consult references.** Read the methodology, leakage, metric, diagnostics, finding-ID, and report-guideline references as needed.
9. **Present evidence.** Summarize findings while separating measured facts, statistical observations, suspected problems, and unverified assumptions. State limitations and skipped checks. Do not modify user files unless explicitly asked.

## Running from a source checkout

The repository stores this skill at its root, alongside `pyproject.toml`, `auditor/`, `scripts/`, and `references/`. Run these commands from that repository root:

```bash
python -m pip install .
ml-audit --help
```

To inspect the CLI wrapper directly:

```bash
python scripts/run_audit.py --help
```

The Agent Skills format expects a skill to be installed as a folder. When installing this repository as a filesystem-based skill, use a local folder named `ml-model-auditor` (matching the frontmatter `name`) and place that folder in the skills directory configured by your agent host. For example:

```bash
git clone https://github.com/NPatel-ui/Agents-Skills.git ml-model-auditor
```

The host-specific skills directory and activation/reload behavior vary. Do not assume an AI agent host automatically installs Python dependencies or executes skill scripts.

## Interpreting results

- Prioritize critical and high-severity findings, but inspect the evidence behind each.
- Preserve the distinction between `MEASURED_FACT`, `STATISTICAL_OBSERVATION`, `SUSPECTED_PROBLEM`, and `UNVERIFIED_ASSUMPTION`.
- Compare model metrics with the relevant dummy baseline when reported.
- State which checks did not execute and why.
- Treat correlation alone as a signal, not proof of leakage.
- Explain recommendations without silently changing the user's code or data.

## References (progressive disclosure)

Read these documents when the corresponding detail is needed:
- [Audit methodology](references/audit_methodology.md) — evidence categories, rules, and threshold rationale.
- [Data leakage](references/data_leakage.md) — leakage types and confirmed versus potential criteria.
- [Evaluation metrics](references/evaluation_metrics.md) — classification, regression, imbalance, and calibration.
- [Model diagnostics](references/model_diagnostics.md) — overfitting, explainability, and robustness.
- [Finding IDs](references/finding_ids.md) — stable identifiers for audit rules.
- [Report guidelines](references/report_guidelines.md) — report structure and incomplete-audit disclosure.
