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

## Quick start: install the Python engine

Requires Python 3.10 or newer.

Install directly from GitHub:

```bash
python -m pip install "git+https://github.com/NPatel-ui/Agents-Skills.git"
```

Check the installed command:

```bash
ml-audit --help
```

Run a full audit using training and test datasets:

```bash
ml-audit --train train.csv --test test.csv --target churn --code train.py --output-dir ./audit_output
```

Install development and optional dependencies only when needed:

```bash
git clone https://github.com/NPatel-ui/Agents-Skills.git
cd Agents-Skills
python -m pip install -e ".[dev]"
# Optional format/explainability dependencies:
python -m pip install -e ".[excel,parquet,shap]"
```

## Install as an Agent Skill

This repository publishes the skill in the standard `skills/ml-model-auditor/` directory. Install it with the Skills CLI:

```bash
npx skills add NPatel-ui/Agents-Skills --skill ml-model-auditor
```

The command installs the skill instructions and bundled reference documents into the agent skill location supported by the Skills CLI. To install globally for the agent(s) detected on the machine, use:

```bash
npx skills add NPatel-ui/Agents-Skills --skill ml-model-auditor --global
```

You can target particular agents using the CLI's `--agent` option, for example:

```bash
npx skills add NPatel-ui/Agents-Skills --skill ml-model-auditor --agent claude-code --agent codex
```

**Important: the skill and Python engine are separate installs.** The Skills CLI installs the agent instructions; it does not install Python dependencies or the `ml-audit` executable. Install the Python engine separately in the Python environment accessible to your agent:

```bash
python -m pip install "git+https://github.com/NPatel-ui/Agents-Skills.git"
ml-audit --help
```

The Skills CLI supports a defined set of agent integrations, not every AI application. Agent names, discovery locations, and activation/reload behavior depend on the CLI and the host. See the [Skills CLI documentation](https://github.com/vercel-labs/skills/tree/main/docs) for current supported agents and options.

Once both parts are installed, ask your agent to audit a dataset, inspect a training pipeline, investigate possible leakage, evaluate predictions, or explain an audit report.

## CLI examples

Full audit using train/test datasets and a training script:

```bash
ml-audit --train train.csv --test test.csv --target churn --code train.py --output-dir ./audit_output
```

Predictions-only audit (does not require loading a serialized model):

```bash
ml-audit --predictions preds.csv --task classification --output-dir ./audit_output
```

The source checkout also includes standalone scripts in `scripts/`. From the repository root:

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
- **Predictions CSV:** requires `y_true` and `y_pred`; probability columns can be supplied for supported classification diagnostics.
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

The auditor generates Markdown and JSON reports, along with diagnostic plots when applicable. Runnable examples and sample outputs are provided in `examples/`. Methodology, leakage definitions, metric interpretation, diagnostics, finding IDs, and report guidance are bundled with the skill in `skills/ml-model-auditor/references/` and maintained in `references/`.

## Development and tests

From the repository root:

```bash
python -m pip install -e ".[dev]"
python -m pytest
```

The GitHub Actions workflow runs the test suite on Python 3.10, 3.11, and 3.12.

## Repository structure

```text
Agents-Skills/
├── .github/
│   └── workflows/
├── skills/
│   └── ml-model-auditor/
│       ├── SKILL.md
│       └── references/
├── auditor/
├── scripts/
├── references/
├── examples/
├── templates/
├── tests/
├── pyproject.toml
├── README.md
├── CONTRIBUTING.md
└── LICENSE
```

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md). Contributions and suggestions are welcome.

## License

Licensed under the MIT License. See [LICENSE](LICENSE).
