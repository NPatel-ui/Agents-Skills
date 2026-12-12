"""Evidence-based Markdown and schema-validated JSON report generator."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from auditor.schema import (
    AuditResult,
    Category,
    Finding,
    LeakageStatus,
    Severity,
    validate_audit_result_dict,
)

DEFAULT_TEMPLATE_PATH = Path(__file__).resolve().parents[1] / "templates" / "audit_report.md"

SEVERITY_ORDER = {
    Severity.CRITICAL.value: 0,
    Severity.HIGH.value: 1,
    Severity.MEDIUM.value: 2,
    Severity.LOW.value: 3,
    Severity.INFORMATIONAL.value: 4,
}


def _format_finding(f: Finding) -> str:
    """Format a single Finding with all required fields."""
    status_str = f" | **Status:** `{f.status}`" if f.status else ""
    evidence_str = json.dumps(f.evidence, indent=2) if f.evidence else "{}"
    lines = [
        f"### [{f.id}] {f.title}",
        f"- **Severity:** `{f.severity}` | **Confidence:** `{f.confidence}` | **Category:** `{f.category}`{status_str}",
        f"- **Explanation:** {f.explanation or 'N/A'}",
        f"- **Recommendation:** {f.recommendation or 'N/A'}",
    ]
    if f.limitations:
        lines.append(f"- **Limitations:** {f.limitations}")
    lines.append(f"- **Evidence:**\n```json\n{evidence_str}\n```")
    return "\n".join(lines)


def _format_findings_by_category(findings: list[Finding], empty_msg: str) -> str:
    """Group findings explicitly by epistemic category."""
    if not findings:
        return empty_msg

    ordered_cats = [
        (Category.MEASURED_FACT.value, "Measured Facts"),
        (Category.STATISTICAL_OBSERVATION.value, "Statistical Observations"),
        (Category.SUSPECTED_PROBLEM.value, "Suspected Problems"),
        (Category.UNVERIFIED_ASSUMPTION.value, "Unverified Assumptions"),
    ]
    parts: list[str] = []
    for cat_key, cat_label in ordered_cats:
        subset = sorted(
            [f for f in findings if f.category == cat_key],
            key=lambda x: SEVERITY_ORDER.get(x.severity, 99),
        )
        if subset:
            parts.append(f"#### {cat_label}\n")
            parts.extend(_format_finding(f) for f in subset)
    return "\n\n".join(parts)


def _format_artifacts(artifacts: list[str], prefix_filter: str | None = None, base_dir: Path | None = None) -> str:
    """Render Markdown image links for matching plot artifacts."""
    matched = [a for a in artifacts if prefix_filter is None or Path(a).name.startswith(prefix_filter)]
    if not matched:
        return ""
    lines = ["\n**Visualizations:**\n"]
    for art in matched:
        art_path = Path(art)
        if base_dir is not None:
            try:
                rel = art_path.relative_to(base_dir)
                link = rel.as_posix()
            except ValueError:
                link = art_path.name
        else:
            link = art_path.name
        lines.append(f"![{art_path.stem}]({link})")
    return "\n".join(lines)


def render_markdown_report(
    result: AuditResult,
    template_path: str | Path | None = None,
    output_dir: str | Path | None = None,
) -> str:
    """Render a complete 14-section Markdown report from an AuditResult."""
    tpl_path = Path(template_path) if template_path else DEFAULT_TEMPLATE_PATH
    template = tpl_path.read_text(encoding="utf-8")
    base_dir = Path(output_dir) if output_dir else None

    all_findings = result.all_findings
    executed = result.executed_checks
    skipped = result.skipped_checks

    sev_counts = {s.value: 0 for s in Severity}
    for f in all_findings:
        sev_counts[f.severity] = sev_counts.get(f.severity, 0) + 1

    confirmed_leaks = [f for f in all_findings if f.status == LeakageStatus.CONFIRMED.value]
    potential_leaks = [f for f in all_findings if f.status == LeakageStatus.POTENTIAL.value]

    # Completeness banner
    if skipped:
        skipped_names = ", ".join(f"`{c.check_name}` ({c.skipped_reason})" for c in skipped)
        completeness_banner = (
            f"**INCOMPLETE AUDIT WARNING:** {len(skipped)} check(s) did not execute and are NOT marked as passed: "
            f"{skipped_names}."
        )
    else:
        completeness_banner = (
            f"All {len(executed)} scheduled check(s) executed. Review findings and limitations below."
        )

    # 1. Executive Summary (strictly data-driven)
    exec_lines = [
        f"- **Checks Executed:** {len(executed)} | **Checks Skipped:** {len(skipped)}",
        (
            f"- **Findings by Severity:** CRITICAL={sev_counts['CRITICAL']}, HIGH={sev_counts['HIGH']}, "
            f"MEDIUM={sev_counts['MEDIUM']}, LOW={sev_counts['LOW']}, INFORMATIONAL={sev_counts['INFORMATIONAL']}"
        ),
        f"- **Leakage Status:** {len(confirmed_leaks)} CONFIRMED, {len(potential_leaks)} POTENTIAL",
    ]
    if "classification" in result.metrics:
        cm = result.metrics["classification"]
        dummy = cm.get("dummy_baseline", {})
        exec_lines.append(
            f"- **Classification Performance ({cm.get('split_name', 'test')}):** "
            f"Accuracy={cm.get('accuracy', 0):.4f} (Dummy={dummy.get('accuracy', 0):.4f}), "
            f"Macro-F1={cm.get('macro_f1', 0):.4f}, Balanced Accuracy={cm.get('balanced_accuracy', 0):.4f}"
        )
    if "regression" in result.metrics:
        rm = result.metrics["regression"]
        dummy = rm.get("dummy_baseline", {})
        exec_lines.append(
            f"- **Regression Performance ({rm.get('split_name', 'test')}):** "
            f"RMSE={rm.get('rmse', 0):.4f} (Dummy={dummy.get('rmse', 0):.4f}), "
            f"MAE={rm.get('mae', 0):.4f}, R2={rm.get('r2', 0):.4f}"
        )
    executive_summary = "\n".join(exec_lines)

    # 2. Project Information
    proj_lines = [f"- **{k}:** `{v}`" for k, v in result.project_info.items()]
    if not proj_lines:
        proj_lines = ["- No project metadata provided."]
    project_information = "\n".join(proj_lines)

    # 3. Dataset Overview
    ds_metrics = result.metrics.get("dataset", {})
    ds_test_metrics = result.metrics.get("dataset_test", {})
    if ds_metrics:
        ds_lines = [
            f"- **Primary Split ({ds_metrics.get('split_name', 'train')}):** {ds_metrics.get('n_rows')} rows, {ds_metrics.get('n_cols')} columns (Sampled: {ds_metrics.get('sampled_rows')})",
            f"- **Duplicate Rows ({ds_metrics.get('split_name', 'train')}):** {ds_metrics.get('duplicate_rows')} ({ds_metrics.get('duplicate_row_ratio', 0):.2%})",
        ]
        if ds_metrics.get("missing_counts"):
            ds_lines.append(f"- **Missing Values ({ds_metrics.get('split_name', 'train')}):** {ds_metrics['missing_counts']}")
        if ds_test_metrics:
            ds_lines.append(
                f"- **Test Split:** {ds_test_metrics.get('n_rows')} rows, {ds_test_metrics.get('n_cols')} columns, "
                f"Missing Values: {ds_test_metrics.get('missing_counts', {})}"
            )
        if ds_metrics.get("class_distribution"):
            cd = ds_metrics["class_distribution"]
            ds_lines.append(
                f"- **Class Imbalance Ratio:** {cd.get('imbalance_ratio')}:1 "
                f"(Majority: `{cd.get('majority_class')}`, Minority: `{cd.get('minority_class')}`)"
            )
        dataset_overview = "\n".join(ds_lines) + _format_artifacts(result.artifacts, "dataset_", base_dir)
    else:
        dataset_overview = "Dataset profiling was not executed (no dataset provided)."

    # 4..10 Module sections
    def module_findings(mod_name: str) -> list[Finding]:
        return [f for f in all_findings if f.module == mod_name]

    data_quality_findings = _format_findings_by_category(
        module_findings("dataset"), "No data quality issues flagged in executed dataset checks."
    )
    data_leakage_assessment = _format_findings_by_category(
        module_findings("leakage"), "No data leakage issues flagged in executed leakage checks."
    )
    training_process_assessment = _format_findings_by_category(
        module_findings("training"), "No training process issues flagged."
    )

    # 7. Model Performance
    perf_parts: list[str] = []
    if "classification" in result.metrics:
        cm = result.metrics["classification"]
        perf_parts.append(
            "### Classification Metrics\n```json\n"
            + json.dumps({k: v for k, v in cm.items() if k != "classification_report"}, indent=2)
            + "\n```"
        )
        perf_parts.append(_format_artifacts(result.artifacts, "classification_", base_dir))
    if "regression" in result.metrics:
        rm = result.metrics["regression"]
        dummy_r = rm.get("dummy_baseline", {})
        rmse_val = rm.get("rmse")
        mae_val = rm.get("mae")
        t_mean = rm.get("target_mean")
        t_std = rm.get("target_std")
        rmse_pct_m = rm.get("rmse_pct_of_mean")
        rmse_pct_s = rm.get("rmse_pct_of_std")
        mae_pct_m = rm.get("mae_pct_of_mean")
        mae_pct_s = rm.get("mae_pct_of_std")
        interp_lines = ["### Regression Scale Interpretation"]
        if rmse_val is not None and t_mean is not None and t_std is not None:
            rmse_m_str = f"{rmse_pct_m:.1f}%" if rmse_pct_m is not None else "N/A"
            rmse_s_str = f"{rmse_pct_s:.1f}%" if rmse_pct_s is not None else "N/A"
            mae_m_str = f"{mae_pct_m:.1f}%" if mae_pct_m is not None else "N/A"
            mae_s_str = f"{mae_pct_s:.1f}%" if mae_pct_s is not None else "N/A"
            interp_lines.append(
                f"- On the target scale (mean={t_mean:.2f} target units, std={t_std:.2f} target units), "
                f"**RMSE is {rmse_val:.2f} target units** ({rmse_m_str} of target mean, {rmse_s_str} of target std) "
                f"and **MAE is {mae_val:.2f} target units** ({mae_m_str} of target mean, {mae_s_str} of target std)."
            )
        if dummy_r:
            interp_lines.append(
                f"- Compared to a mean-predictor baseline (RMSE={dummy_r.get('rmse', 0):.2f}, "
                f"MAE={dummy_r.get('mae', 0):.2f}), the model achieves an RMSE skill score of "
                f"**{dummy_r.get('rmse_skill', 0):.3f}**."
            )
        perf_parts.append("\n".join(interp_lines))
        perf_parts.append("### Regression Metrics\n```json\n" + json.dumps(rm, indent=2) + "\n```")
        perf_parts.append(_format_artifacts(result.artifacts, "regression_", base_dir))
    perf_findings = module_findings("classification") + module_findings("regression")
    perf_parts.append(_format_findings_by_category(perf_findings, "No performance anomalies flagged."))
    model_performance = "\n\n".join(p for p in perf_parts if p)

    # 8. Overfitting
    diag_parts = []
    if "diagnostics" in result.metrics:
        diag_parts.append("```json\n" + json.dumps(result.metrics["diagnostics"], indent=2) + "\n```")
    diag_parts.append(_format_artifacts(result.artifacts, "diagnostics_", base_dir))
    diag_parts.append(
        _format_findings_by_category(module_findings("diagnostics"), "No overfitting/underfitting issues flagged.")
    )
    overfitting_analysis = "\n\n".join(p for p in diag_parts if p)

    # 9. Explainability
    exp_parts = []
    if "explainability" in result.metrics:
        exp_parts.append("```json\n" + json.dumps(result.metrics["explainability"], indent=2) + "\n```")
    exp_parts.append(_format_artifacts(result.artifacts, "explainability_", base_dir))
    exp_parts.append(
        _format_findings_by_category(module_findings("explainability"), "No explainability anomalies flagged.")
    )
    explainability_findings = "\n\n".join(p for p in exp_parts if p)

    # 10. Reliability
    rob_parts = []
    if "robustness" in result.metrics:
        rob_parts.append("```json\n" + json.dumps(result.metrics["robustness"], indent=2) + "\n```")
    rob_parts.append(
        _format_findings_by_category(module_findings("robustness"), "No robustness issues flagged.")
    )
    reliability_assessment = "\n\n".join(p for p in rob_parts if p)

    # 11. Critical & High Issues
    crit_high = sorted(
        [f for f in all_findings if f.severity in {Severity.CRITICAL.value, Severity.HIGH.value}],
        key=lambda x: SEVERITY_ORDER.get(x.severity, 99),
    )
    critical_issues = (
        "\n\n".join(_format_finding(f) for f in crit_high)
        if crit_high
        else "No CRITICAL or HIGH severity issues were detected in executed checks."
    )

    # 12. Improvement Recommendations
    recs: list[str] = []
    seen_recs: set[str] = set()
    for f in sorted(all_findings, key=lambda x: SEVERITY_ORDER.get(x.severity, 99)):
        if f.recommendation and f.recommendation not in seen_recs:
            seen_recs.add(f.recommendation)
            recs.append(f"- **[{f.severity}] ({f.id}):** {f.recommendation}")
    improvement_recommendations = "\n".join(recs) if recs else "- No remediation actions required based on executed checks."

    # 13. Audit Limitations & Skipped Checks
    lim_lines = [f"- {lim}" for lim in result.limitations]
    for chk in skipped:
        lim_lines.append(f"- **Skipped Check `{chk.check_name}`:** {chk.skipped_reason}")
    audit_limitations = "\n".join(lim_lines) if lim_lines else "- No additional limitations recorded."

    # 14. Final Assessment
    if sev_counts["CRITICAL"] > 0 or confirmed_leaks:
        verdict = "FAIL / DO NOT DEPLOY AS-IS: Critical issues or confirmed data leakage detected."
    elif sev_counts["HIGH"] > 0:
        verdict = "CONDITIONAL / REMEDIATION NEEDED: High-severity findings require investigation before deployment."
    elif skipped:
        verdict = "INCOMPLETE AUDIT: No critical/high issues in executed checks, but skipped checks leave blind spots."
    else:
        verdict = "PASS WITH STANDARD MONITORING: No critical or high-severity issues detected in executed checks."
    final_assessment = f"**Verdict:** {verdict}"

    replacements = {
        "{{timestamp}}": result.timestamp,
        "{{schema_version}}": result.schema_version,
        "{{tool_version}}": result.tool_version,
        "{{audit_completeness_banner}}": completeness_banner,
        "{{executive_summary}}": executive_summary,
        "{{project_information}}": project_information,
        "{{dataset_overview}}": dataset_overview,
        "{{data_quality_findings}}": data_quality_findings,
        "{{data_leakage_assessment}}": data_leakage_assessment,
        "{{training_process_assessment}}": training_process_assessment,
        "{{model_performance}}": model_performance,
        "{{overfitting_analysis}}": overfitting_analysis,
        "{{explainability_findings}}": explainability_findings,
        "{{reliability_assessment}}": reliability_assessment,
        "{{critical_issues}}": critical_issues,
        "{{improvement_recommendations}}": improvement_recommendations,
        "{{audit_limitations}}": audit_limitations,
        "{{final_assessment}}": final_assessment,
    }
    rendered = template
    for placeholder, value in replacements.items():
        rendered = rendered.replace(placeholder, value)
    return rendered


def _relative_artifacts(artifacts: list[str], base_dir: Path) -> list[str]:
    """Return artifact paths relative to the output directory (never absolute or user-specific)."""
    base = base_dir.resolve()
    cleaned: list[str] = []
    for art in artifacts:
        path = Path(art)
        try:
            cleaned.append(path.resolve().relative_to(base).as_posix())
        except ValueError:
            # Not inside the output dir (e.g. a Windows path read on Linux): keep only the file name.
            cleaned.append(re.split(r"[\\/]", art)[-1])
    return cleaned


def generate_reports(
    result: AuditResult,
    output_dir: str | Path,
    template_path: str | Path | None = None,
) -> tuple[Path, Path]:
    """Validate AuditResult against schema and write audit_report.json and audit_report.md."""
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    result.ensure_unique_finding_ids()
    result.artifacts = _relative_artifacts(result.artifacts, out_path)

    raw_json = result.to_json(indent=2)
    parsed = json.loads(raw_json)
    errors = validate_audit_result_dict(parsed)
    if errors:
        raise ValueError(f"AuditResult failed schema validation: {errors}")

    json_path = out_path / "audit_report.json"
    with open(json_path, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(raw_json)

    md_text = render_markdown_report(result, template_path=template_path, output_dir=out_path)
    md_path = out_path / "audit_report.md"
    with open(md_path, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(md_text)

    return json_path, md_path
