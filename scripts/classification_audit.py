"""Standalone CLI wrapper for classification performance and calibration auditing."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from auditor.classification import audit_classification
from auditor.config import load_config
from auditor.io import load_predictions_csv
from auditor.schema import sanitize_for_json


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Audit classification predictions CSV.")
    parser.add_argument("--predictions", required=True, help="Predictions CSV (y_true, y_pred, optional y_proba)")
    parser.add_argument("--positive-label", help="Positive class label for binary tasks")
    parser.add_argument("--output-dir", help="Optional output directory for plots")
    parser.add_argument("--config", help="Path to YAML/JSON config file")
    args = parser.parse_args(argv)

    cfg = load_config(args.config)
    df = load_predictions_csv(args.predictions)
    y_proba = None
    if "y_proba" in df.columns:
        y_proba = df["y_proba"].to_numpy(dtype=float)
    else:
        pcols = sorted([c for c in df.columns if str(c).startswith("y_proba_")])
        if pcols:
            y_proba = df[pcols].to_numpy(dtype=float)

    res = audit_classification(
        y_true=df["y_true"],
        y_pred=df["y_pred"],
        y_proba=y_proba,
        positive_label=args.positive_label,
        config=cfg,
        output_dir=args.output_dir,
    )
    payload = sanitize_for_json(
        {
            "checks": [c.to_dict() for c in res.checks],
            "metrics": res.metrics,
            "artifacts": res.artifacts,
            "limitations": res.limitations,
        }
    )
    print(json.dumps(payload, indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
