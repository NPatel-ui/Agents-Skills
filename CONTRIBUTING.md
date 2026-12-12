# Contributing to ML Model Auditor

Thank you for your interest in contributing!

## Development Setup

```bash
git clone <repo-url>
cd ml-model-auditor
pip install -e ".[dev]"
pytest
```

## Guidelines

- Follow PEP 8, use type hints and concise docstrings.
- Never hardcode magic thresholds inside audit modules; add them to `AuditConfig` in `auditor/config.py` and document the rationale in `references/audit_methodology.md`.
- Every check that does not run must be recorded as `executed=False` with `passed=None` and a clear `skipped_reason`.
- Never execute untrusted user code; static code checks must use `ast`.
- Add deterministic `pytest` tests for every new check or bug fix.
