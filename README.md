# ML Model Auditor

Local-first, evidence-based auditing for **scikit-learn classification and regression projects** — available as both a Python CLI and an Agent Skill.

[![Tests](https://github.com/NPatel-ui/Agents-Skills/actions/workflows/tests.yml/badge.svg)](https://github.com/NPatel-ui/Agents-Skills/actions/workflows/tests.yml)
[![Python](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

ML Model Auditor inspects tabular datasets, Python training code, predictions, and supported fitted estimators locally. It helps identify data-quality problems, possible data leakage, evaluation mistakes, overfitting signals, and robustness concerns. Reports clearly distinguish measured facts from statistical observations, suspected problems, and unverified assumptions.

## Features

- **Dataset quality:** missing values, duplicate rows and columns, constant columns, infinite values, numeric values stored as strings, outliers, and class imbalance.
- **Data leakage analysis:** train/test row overlap, ID and group overlap, temporal overlap, suspicious feature names, feature-target association signals, and static Python AST checks for preprocessing before splitting.
- **Training-process review:** split strategy, random state, stratification, shuffling, and pipeline usage.
- **Classification and regression evaluation:** model metrics, dummy baselines, calibration, threshold analysis, residual diagnostics, and scale-aware error interpretation.
- **Model diagnostics:** overfitting signals, learning curves, permutation importance, determinism, perturbation sensitivity, and missing-input probes.
- **Structured reports:** Markdown and JSON reports with evidence categories: `MEASURED_FACT`, `STATISTICAL_OBSERVATION`, `SUSPECTED_PROBLEM`, and `UNVERIFIED_ASSUMPTION`.

## Installation

### 1. Install the Python engine

Requires **Python 3.10 or newer**.

Install directly from GitHub:

```bash
python -m pip install "git+https://github.com/NPatel-ui/Agents-Skills.git"
```

Verify the installation:

```bash
ml-audit --help
```

### 2. Install the Agent Skill

The skill instructions and reference documents are published in `skills/ml-model-auditor/`. Install them with the Skills CLI:

```bash
npx skills add NPatel-ui/Agents-Skills --skill ml-model-auditor
```

To install globally for the agents detected by the CLI:

```bash
npx skills add NPatel-ui/Agents-Skills --skill ml-model-auditor --global
```

To target specific supported agents:

```bash
npx skills add NPatel-ui/Agents-Skills --skill ml-model-auditor --agent claude-code --agent codex
```

> **Note:** The Skills CLI installs the agent instructions and bundled references. It does not install the Python engine or its dependencies. Install both components, and ensure the agent can access the same Python environment where `ml-audit` is installed. The Skills CLI supports a defined set of agent integrations, not every AI application. See the [Skills CLI documentation](https://github.com/vercel-labs/skills/tree/main/docs) for current supported agents and options.

## Quick start

Run a full audit using separate training and test datasets:

```bash
ml-audit \
  --train train.csv \
  --test test.csv \
  --target churn \
  --code train.py \
  --output-dir ./audit_output
```

Run an audit using a predictions CSV (without loading a serialized model):

```bash
ml-audit \
  --predictions predictions.csv \
  --task classification \
  --output-dir ./audit_output
```

The predictions CSV must contain `y_true` and `y_pred`. Probability columns are optional for supported classification diagnostics.

View all available options:

```bash
ml-audit --help
```

## Usage

### Command-line interface

The CLI supports these input routes:

| Input | Option | Description |
|---|---|---|
| Training dataset | `--train` | Training CSV, Excel, or Parquet file |
| Test dataset | `--test` | Test or validation CSV, Excel, or Parquet file |
| Single dataset | `--data` | One dataset, optionally using `--split-column` |
| Predictions | `--predictions` | CSV containing `y_true` and `y_pred` |
| Training code | `--code` | Python files for static AST inspection |
| Target | `--target` | Target column name |
| Task | `--task` | `auto`, `classification`, or `regression` |
| Output | `--output-dir` | Directory for generated reports and plots |

Excel and Parquet inputs require their optional dependencies. Use `ml-audit --help` for the complete list of supported arguments.

### Python API

You can also run an audit from Python:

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

### Reports

The auditor generates Markdown and JSON reports, along with diagnostic plots when available. Review the report's evidence, executed checks, and limitations; checks that could not run are reported as skipped rather than treated as passed.

## Safety and limitations

- **Local processing:** designed to audit data locally without uploading datasets to a remote service.
- **No source execution:** static inspection of training code uses Python AST analysis; it does not execute the inspected training script.
- **Serialized model caution:** pickle/joblib deserialization can execute code. Never load untrusted model files. Unsafe loading is restricted unless explicitly enabled.
- **Evidence, not guarantees:** findings are diagnostic evidence, not a guarantee that a model is safe, fair, unbiased, or production-ready.
- **Leakage interpretation:** correlation and suspicious feature names are signals; they do not prove leakage on their own.
- **Scope:** focuses on tabular scikit-learn classification and regression. It does not automatically repair pipelines or train models from scratch.

## Development

Clone the repository and install the development dependencies:

```bash
git clone https://github.com/NPatel-ui/Agents-Skills.git
cd Agents-Skills
python -m pip install -e ".[dev]"
```

Run the tests:

```bash
python -m pytest
```

Install optional dependencies only when required:

```bash
python -m pip install -e ".[excel,parquet,shap]"
```

The GitHub Actions workflow runs the Python test suite on Python 3.10, 3.11, and 3.12, checks that the Skills CLI can discover the skill, and verifies that the built wheel includes the default report template.

## Project structure

```text
Agents-Skills/
├── .github/
│   └── workflows/
├── skills/
│   └── ml-model-auditor/
│       ├── SKILL.md
│       └── references/
├── auditor/
│   └── templates/
│       └── audit_report.md
├── scripts/
├── references/
├── examples/
├── tests/
├── pyproject.toml
├── README.md
├── CONTRIBUTING.md
└── LICENSE
```

## Contributing

Contributions, bug reports, and suggestions are welcome. See the [contribution guidelines](CONTRIBUTING.md) before submitting changes.

## License

This project is licensed under the [MIT License](LICENSE).
