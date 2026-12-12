# Changelog

## [1.0.0]

First public release.

- Dataset, leakage, training-process, classification, regression, overfitting, explainability and robustness auditors for scikit-learn projects.
- Markdown (14 sections) and schema-validated JSON reports; skipped checks are recorded as `executed=false`, never as passed.
- Leakage findings distinguish CONFIRMED from POTENTIAL. Cross-split row matches are CONFIRMED duplicates only when the compared columns identify training rows; otherwise they are POTENTIAL collisions. Association findings are capped at MEDIUM unless corroborated.
- Multiclass targets use the correlation ratio (not Pearson on class codes) for feature-target association.
- Stable per-rule finding IDs (see `references/finding_ids.md`).
- Reports use paths relative to the output directory and LF line endings.
- Safe by default: model files are refused unless `--allow-unsafe-load` is passed; project code is analysed with `ast`, never executed.
