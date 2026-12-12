---
name: ml-model-auditor
description: Audits tabular scikit-learn classification and regression projects for data quality, possible leakage, training-process issues, evaluation mistakes, overfitting, explainability, and robustness. Use when a user asks to audit an ML dataset, model, predictions, or training pipeline.
license: MIT
compatibility: Python 3.10+ and the ML Model Auditor Python package. The agent environment must be able to run the `ml-audit` command.
---

# ML Model Auditor

Use the ML Model Auditor CLI to run local, evidence-based audits. The skill instructions and the Python auditing engine are installed separately.

## Setup

1. Check whether `ml-audit` is available by running `ml-audit --help`.
2. If it is missing, explain that the Python engine must be installed in the same environment the agent can access. Ask permission before installing anything. The user can install it with:

   ```bash
   python -m pip install "git+https://github.com/NPatel-ui/Agents-Skills.git"
   ```

3. Re-check `ml-audit --help`. If the command is still unavailable, report the environment/PATH issue; do not pretend the auditor ran.

## When to use

Activate this skill when the user wants to:
- Inspect tabular data quality, missing values, duplicates, outliers, or class imbalance.
- Investigate train/test overlap, possible data leakage, suspicious features, temporal or group overlap.
- Review a Python training script's split strategy, preprocessing order, stratification, pipelines, or random-state handling.
- Evaluate classification or regression predictions against baselines and relevant diagnostics.
- Investigate overfitting, feature importance, or robustness signals.
- Generate or explain a structured Markdown and JSON audit report.

## Safety and integrity

- Keep datasets and audit processing local. Do not upload data to external services.
- Never overwrite or modify original datasets, training scripts, or model files.
- Use a dedicated output directory and write generated files only there.
- Prefer a predictions CSV over loading a serialized model.
- Never load an untrusted pickle/joblib model. Deserialization can execute code. Only use `--allow-unsafe-load` after the user explicitly understands and accepts the risk.
- Static code inspection must not execute the user's training script.
- Do not install dependencies or change project files without the user's permission.
- Never fabricate metrics or claim a skipped/unexecuted check passed.
- Ask before changing the user's model, pipeline, or project files.

## Workflow

1. Inspect the available dataset, predictions, training code, and model artifacts. Ask for essential missing details such as target, time, group, or ID columns.
2. Check the CLI with `ml-audit --help`.
3. Choose the least risky input route:
   - Dataset files: `--train` and `--test`, or `--data`.
   - Prediction file: `--predictions`; it must contain `y_true` and `y_pred`. Optional probability columns may be supplied.
   - Training source: `--code` for static AST inspection.
   - Serialized estimator: only if trusted and the user accepts the deserialization risk.
4. Run the audit in a new, dedicated output directory. Example:

   ```bash
   ml-audit --train train.csv --test test.csv --target target --code train.py --output-dir ./audit_output
   ```

   Predictions-only example:

   ```bash
   ml-audit --predictions predictions.csv --task classification --output-dir ./audit_output
   ```

5. Read the generated Markdown and JSON reports. Identify which checks executed and explain skipped checks and their reasons.
6. Separate confirmed structural evidence from statistical observations, heuristic signals, and assumptions. Correlation alone does not prove leakage.
7. Explain important plots and diagnostics when generated.
8. Present findings, evidence, severity, limitations, and practical next steps. Do not silently change the user's data or code.

## Interpreting findings

Preserve the auditor's epistemic categories:
- `MEASURED_FACT`
- `STATISTICAL_OBSERVATION`
- `SUSPECTED_PROBLEM`
- `UNVERIFIED_ASSUMPTION`

Treat these as distinct levels of evidence. A diagnostic finding is not a guarantee that a model is safe, fair, unbiased, or production-ready.

## Reference material

Read the bundled references when relevant:
- [Audit methodology](references/audit_methodology.md)
- [Data leakage taxonomy](references/data_leakage.md)
- [Evaluation metrics](references/evaluation_metrics.md)
- [Model diagnostics](references/model_diagnostics.md)
- [Finding IDs](references/finding_ids.md)
- [Report guidelines](references/report_guidelines.md)

## Output expectations

The CLI writes audit artifacts to the selected output directory, including Markdown and JSON reports and plots when applicable. Summarize the most important findings in plain language, link or identify the generated files, and clearly state what the available inputs did not allow the auditor to verify.
