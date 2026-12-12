"""Standalone CLI wrapper for regression performance and residual diagnostics."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from auditor.config import load_config
from auditor.io import load_predictions_csv
from auditor.regression import audit_regression
from auditor.schema import sanitize_for_json


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Audit regression predictions CSV.")
    parser.add_argument("--predictions", required=True, help="Predictions CSV (y_true, y_pred)")
    parser.add_argument("--n-features", type=int, help="Number of features for adjusted R2")
    parser.add_argument("--output-dir", help="Optional output directory for plots")
    parser.add_argument("--config", help="Path to YAML/JSON config file")
    args = parser.parse_args(argv)

    cfg = load_config(args.config)
    df = load_predictions_csv(args.predictions)
    res = audit_regression(
        y_true=df["y_true"],
        y_pred=df["y_pred"],
        n_features=args.n_features,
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
