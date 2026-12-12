# Contributing to Agents-Skills

Thank you for your interest in contributing to **Agents-Skills**.

The repository currently contains the ML Model Auditor Agent Skill and its supporting Python package. This is a root-level single-skill layout: `SKILL.md`, `auditor/`, `scripts/`, `references/`, `examples/`, `templates/`, and `tests/` are located alongside the root `pyproject.toml`.

## Development setup

Requires Python 3.10 or newer.

Clone the repository:

```bash
git clone https://github.com/NPatel-ui/Agents-Skills.git
cd Agents-Skills
```

(Optional) Create and activate a virtual environment:

```bash
python -m venv .venv
```

On macOS/Linux:

```bash
source .venv/bin/activate
```

On Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
```

Install the package and development dependencies from the repository root (the directory containing `pyproject.toml`):

```bash
python -m pip install --upgrade pip
python -m pip install -e ".[dev]"
```

Run the test suite from the repository root:

```bash
python -m pytest
```

Check the command-line interface:

```bash
ml-audit --help
```

Optional dependencies are defined in `pyproject.toml`. Install only the extras required for your work, for example:

```bash
python -m pip install -e ".[excel,parquet,shap]"
```

## Repository layout

```text
Agents-Skills/
├── SKILL.md
├── auditor/
├── scripts/
├── references/
├── examples/
├── templates/
├── tests/
├── pyproject.toml
├── README.md
└── CONTRIBUTING.md
```

## Contribution guidelines

- Follow PEP 8, use type hints, and write concise docstrings.
- Keep audit thresholds in `AuditConfig` and document their rationale in the methodology references.
- Record checks that do not run as not executed, with an explicit reason. Never represent skipped checks as passed.
- Do not execute untrusted project code during static analysis. Use AST inspection where appropriate.
- Add deterministic pytest tests for each new check and bug fix.
- Keep findings evidence-based and distinguish measured facts, statistical observations, suspected problems, and unverified assumptions.
- Update relevant documentation and examples when behavior or command-line options change.
- Do not include datasets, credentials, virtual environments, caches, or generated audit output in commits.

## Pull requests

Before opening a pull request:

1. Run the relevant tests with `python -m pytest`.
2. Verify documented commands against the current implementation.
3. Describe what changed and why.
4. Include or update tests for the change.
5. State any limitations or checks that could not be performed.
