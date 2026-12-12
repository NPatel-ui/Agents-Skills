# ML Model Auditor

A local-first, evidence-based auditing engine and **Agent Skill** for scikit-learn classification and regression projects.

> Part of [Agents-Skills](https://github.com/NPatel-ui/Agents-Skills).

ML Model Auditor inspects tabular datasets, Python training code, and model predictions or estimators locally. It helps identify data-quality problems, possible data leakage, evaluation mistakes, overfitting signals, and robustness concerns. Reports distinguish measured facts from statistical observations, suspected problems, and unverified assumptions.

## Why ML Model Auditor?

Machine learning pipelines can produce misleading results because of data leakage, unsuitable train/test splits, class imbalance, overfitting, or poorly interpreted metrics. This tool runs local checks and creates structured Markdown and JSON reports so developers can investigate evidence before making changes.

## Features

- **Dataset quality:** missing values, duplicate rows and columns, constant columns, infinite values, numeric-as-string columns, outliers, and class imbalance.
- **Leakage checks:** train/test overlap, ID/group overlap, temporal overlap, suspicious feature names, feature-target association signals, and static Python AST checks for preprocessing before splitting.
- **Training process review:** split strategy, random state, stratification, shuffling, and pipeline usage.
- **Classification and regression diagnostics:** model metrics, dummy baselines, calibration, threshold sweeps, residual diagnostics, and scale-aware error interpretation.
- **Additional diagnostics:** overfitting signals, learning curves, permutation importance, determinism, perturbation sensitivity, and NaN-handling probes.
- **Evidence-based reports:** JSON and Markdown reports with explicit categories for `MEASURED_FACT`, `STATISTICAL_OBSERVATION`, `SUSPECTED_PROBLEM`, and `UNVERIFIED_ASSUMPTION`.

## Quick start

Requires Python 3.10 or newer.

Clone the repository and enter the ML Model Auditor skill folder:

```bash
git clone https://github.com/NPatel-ui/Agents-Skills.git
cd Agents-Skills/skills/ml-model-auditor
python -m pip install -e .
```

Run an audit using the installed command:

```bash
ml-audit --help
ml-audit --train train.csv --test test.csv --target churn --code train.py --output-dir ./audit_output
```

Install optional extras only when you need them:

```bash
python -m pip install -e ".[excel,parquet,shap,dev]"
```

## Use as an Agent Skill

The skill instructions are in `skills/ml-model-auditor/SKILL.md`. Copy or install the `ml-model-auditor` skill directory into the skills location supported by your AI agent, following that host's current documentation.

Skill discovery and Python package installation are separate steps: the host must discover the skill instructions, and the Python environment executing its scripts must have the package and dependencies installed.

Ask your agent to audit a dataset, inspect a training pipeline, check for possible leakage, evaluate predictions, or explain an existing audit report.

## CLI examples

Full audit using train/test datasets and a training script:

```bash
ml-audit --train train.csv --test test.csv --target churn --code train.py --output-dir ./audit_output
```

Predictions-only audit (does not require loading a serialized model):

```bash
ml-audit --predictions preds.csv --task classification --output-dir ./audit_output
```

The source checkout also includes standalone scripts in `scripts/`. From the skill directory, run for example:

```bash
python scripts/run_audit.py --help
```

## Python API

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

## Input contract

- **Dataset files:** train/test datasets or a dataset with a split column. CSV is supported directly; Excel and Parquet require their optional dependencies.
- **Predictions CSV:** `y_true` and `y_pred`, with optional probability and split columns supported by the CLI.
- **Python API:** DataFrames, arrays, and supported fitted scikit-learn estimators or pipelines.
- **Serialized models:** pickle/joblib loading is unsafe for untrusted files and is restricted unless explicitly enabled. Prefer predictions CSV input where possible.

Use `ml-audit --help` for the exact options supported by the installed version.

## Safety and limitations

- Designed to run locally without uploading datasets to a remote service.
- Static inspection of training code uses Python AST analysis; it does not execute the inspected training script.
- Pickle/joblib files can execute code during deserialization. Load only trusted files and enable unsafe loading only when you understand the risk.
- Findings are diagnostic evidence, not a guarantee that a model is safe, fair, unbiased, or production-ready.
- Correlation or suspicious feature names alone do not prove leakage.
- The project focuses on tabular scikit-learn classification and regression. It does not automatically repair pipelines or train models from scratch.

## Reports and examples

The auditor generates Markdown and JSON reports, along with diagnostic plots when applicable. Runnable examples and sample outputs are provided in `examples/`. Methodology, leakage definitions, metric interpretation, diagnostics, finding IDs, and report guidance are documented in `references/`.

## Development and tests

From the skill directory:

```bash
python -m pip install -e ".[dev]"
python -m pytest
```

## Repository structure

```text
Agents-Skills/
  README.md
  LICENSE
  CONTRIBUTING.md
  CHANGELOG.md
  skills/
    ml-model-auditor/
      SKILL.md
      pyproject.toml
      auditor/
      scripts/
      references/
      examples/
      templates/
      tests/
```

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md). Contributions and suggestions are welcome.

## License

Licensed under the MIT License. See [LICENSE](LICENSE).
