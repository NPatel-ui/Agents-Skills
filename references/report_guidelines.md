# Report Guidelines

## 14-Section Structure

Every generated `audit_report.md` follows `templates/audit_report.md` with 14 numbered sections:
1. Executive Summary (generated from observed metrics and finding counts)
2. Project Information
3. Dataset Overview
4. Data Quality Findings
5. Data Leakage Assessment
6. Training Process Assessment
7. Model Performance
8. Overfitting and Underfitting Analysis
9. Explainability Findings
10. Reliability Assessment
11. Critical Issues
12. Improvement Recommendations
13. Audit Limitations
14. Final Assessment

## Completeness & Honesty Rules

- Any check with `executed=false` must appear in the **Incomplete Audit Warning** banner and in **Section 13 (Audit Limitations)**.
- Never claim an unexecuted check passed.
- Every finding must include `title`, `severity`, `confidence`, `category`, `explanation`, `recommendation`, and concrete `evidence`.
