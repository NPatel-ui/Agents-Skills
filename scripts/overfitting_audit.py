"""Standalone CLI wrapper for overfitting and underfitting diagnostics."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from auditor.config import load_config
from auditor.diagnostics import audit_overfitting
from auditor.schema import sanitize_for_json


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Diagnose overfitting, underfitting, and CV variance.")
    parser.add_argument("--train-score", type=float, required=True, help="Training metric score")
    parser.add_argument("--val-score", type=float, required=True, help="Validation/test metric score")
    parser.add_argument("--baseline-score", type=float, help="Dummy baseline score")
    parser.add_argument("--metric-name", default="score", help="Metric name")
    parser.add_argument("--cv-scores", type=float, nargs="*", help="Cross-validation fold scores")
    parser.add_argument("--config", help="Path to YAML/JSON config file")
    args = parser.parse_args(argv)

    cfg = load_config(args.config)
    res = audit_overfitting(
        train_score=args.train_score,
        val_score=args.val_score,
        baseline_score=args.baseline_score,
        metric_name=args.metric_name,
        cv_scores=args.cv_scores,
        config=cfg,
    )
    payload = sanitize_for_json(
        {"checks": [c.to_dict() for c in res.checks], "metrics": res.metrics, "limitations": res.limitations}
    )
    print(json.dumps(payload, indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
