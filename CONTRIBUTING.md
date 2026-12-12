# Contributing to Agents-Skills

Thank you for your interest in contributing to **Agents-Skills**.

The repository currently includes the ML Model Auditor skill and its supporting Python package under `skills/ml-model-auditor/`.

## Development setup

Clone the repository:

```bash
git clone https://github.com/NPatel-ui/Agents-Skills.git
cd Agents-Skills
```

Install the ML Model Auditor development dependencies from the directory containing its `pyproject.toml`:

```bash
cd skills/ml-model-auditor
python -m pip install -e ".[dev]"
python -m pytest
```

If the package layout changes, keep these instructions aligned with the actual location of `pyproject.toml`.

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

1. Run the relevant tests.
2. Verify documented commands against the current implementation.
3. Describe what changed and why.
4. Include or update tests for the change.
5. State any limitations or checks that could not be performed.
