# Finding IDs

Every finding has a stable ID that names the rule, not the order it appeared in. The same problem always carries the same ID across reports, so IDs can be searched for and referenced in config or issues. If a rule fires more than once in one report, later occurrences get a numeric suffix (`-2`, `-3`). Dataset IDs end with the split name (for example `DATA-DUP-ROWS-TRAIN`); ID-overlap IDs end with the column name.

| ID | Module |
|---|---|
| `CLF-BELOW-BASELINE` | classification |
| `CLF-CALIBRATION` | classification |
| `CLF-IMBALANCE-ACC` | classification |
| `CLF-PERFECT-SCORE` | classification |
| `CLF-THRESHOLD` | classification |
| `CLF-ZERO-RECALL` | classification |
| `DATA-CONSTANT-{split_name.upper()}` | dataset |
| `DATA-DUP-COLS-{split_name.upper()}` | dataset |
| `DATA-DUP-ROWS-{split_name.upper()}` | dataset |
| `DATA-IMBALANCE-MODERATE-{split_name.upper()}` | dataset |
| `DATA-IMBALANCE-SEVERE-{split_name.upper()}` | dataset |
| `DATA-INFINITE-{split_name.upper()}` | dataset |
| `DATA-MISSING-HIGH-{split_name.upper()}` | dataset |
| `DATA-MISSING-MINOR-{split_name.upper()}` | dataset |
| `DATA-MISSING-MODERATE-{split_name.upper()}` | dataset |
| `DATA-NEAR-CONSTANT-{split_name.upper()}` | dataset |
| `DATA-NUMERIC-AS-STRING-{split_name.upper()}` | dataset |
| `DATA-OUTLIERS-{split_name.upper()}` | dataset |
| `DIAG-CV-VARIANCE` | diagnostics |
| `DIAG-OVERFIT` | diagnostics |
| `DIAG-SMALL-SAMPLE` | diagnostics |
| `DIAG-UNDERFIT` | diagnostics |
| `EXP-DOMINANT-FEATURE` | explainability |
| `LEAK-ASSOCIATION` | leakage |
| `LEAK-AST-ERR` | leakage |
| `LEAK-AST-FIT-BEFORE-SPLIT` | leakage |
| `LEAK-AST-TUNE-ON-TEST` | leakage |
| `LEAK-DUP-COLLISION` | leakage |
| `LEAK-DUP-ROWS` | leakage |
| `LEAK-GROUP-OVERLAP` | leakage |
| `LEAK-ID-OVERLAP-{id_col}` | leakage |
| `LEAK-NAME-SUSPICIOUS` | leakage |
| `LEAK-TEMPORAL-IMPACT` | leakage |
| `LEAK-TEMPORAL-OVERLAP` | leakage |
| `REG-BELOW-BASELINE` | regression |
| `REG-BIAS` | regression |
| `REG-CONSTANT-PRED` | regression |
| `REG-HETEROSCEDASTICITY` | regression |
| `REG-INFLUENTIAL` | regression |
| `ROB-MISSING-INPUT` | robustness |
| `ROB-NOISE-SENSITIVITY` | robustness |
| `ROB-NONDETERMINISTIC` | robustness |
| `TRAIN-000` | training |
| `TRAIN-AST-ERR` | training |
| `TRAIN-NO-PIPELINE` | training |
| `TRAIN-NO-SEED` | training |
| `TRAIN-NO-SPLIT` | training |
| `TRAIN-NO-STRATIFY` | training |
| `TRAIN-SHUFFLE-TIME` | training |
