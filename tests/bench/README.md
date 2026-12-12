# Test bench

Scripts that build deliberately flawed (and clean) ML projects so the auditor can be checked end to end.
They are not part of the pytest suite and the generated data is git-ignored.

```bash
python tests/bench/make_testbench.py audit_testbench      # scenarios A-F (clean control, leakage, temporal, imbalance, overfitting, edge cases)
python tests/bench/make_testbench_g.py audit_testbench    # scenario G (fitted sklearn Pipelines, with and without predict_proba)
python tests/bench/run_real_datasets_qa.py                # optional: Iris / California Housing / Titanic false-positive check (needs network)
```

Each scenario folder contains an `EXPECTED.md` describing what the auditor must and must not report.
Model files in scenario G are loaded with `--allow-unsafe-load`; only use files you generated yourself.
