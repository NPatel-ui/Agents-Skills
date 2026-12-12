"""Standalone CLI wrapper to regenerate Markdown & JSON reports from an AuditResult JSON."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from auditor.reporting import generate_reports
from auditor.schema import AuditResult


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Generate Markdown and JSON audit reports from an AuditResult JSON.")
    parser.add_argument("--input-json", required=True, help="Path to existing AuditResult JSON file")
    parser.add_argument("--output-dir", default="./audit_output", help="Output directory")
    parser.add_argument("--template", help="Optional custom Markdown template path")
    args = parser.parse_args(argv)

    data = json.loads(Path(args.input_json).read_text(encoding="utf-8"))
    result = AuditResult.from_dict(data)
    json_path, md_path = generate_reports(result, output_dir=args.output_dir, template_path=args.template)
    print(json.dumps({"json_report": str(json_path), "markdown_report": str(md_path)}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
