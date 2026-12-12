"""Standalone CLI wrapper for model robustness and reliability checks."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from auditor.config import load_config
from auditor.io import load_dataframe, load_model_file
from auditor.robustness import audit_robustness
from auditor.schema import sanitize_for_json


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Audit model determinism, noise sensitivity, and NaN handling.")
    parser.add_argument("--model", required=True, help="Path to .joblib/.pkl model (requires --allow-unsafe-load)")
    parser.add_argument("--allow-unsafe-load", action="store_true", help="Explicitly allow unpickling model file")
    parser.add_argument("--data", required=True, help="Evaluation dataset (.csv, .xlsx, .parquet)")
    parser.add_argument("--target", help="Optional target column to drop from features")
    parser.add_argument("--task", default="classification", choices=["classification", "regression"])
    parser.add_argument("--config", help="Path to YAML/JSON config file")
    args = parser.parse_args(argv)

    cfg = load_config(args.config)
    model = load_model_file(args.model, allow_unsafe_load=args.allow_unsafe_load)
    df = load_dataframe(args.data)
    X = df.drop(columns=[args.target]) if args.target and args.target in df.columns else df

    res = audit_robustness(model=model, X=X, task_type=args.task, config=cfg)
    payload = sanitize_for_json(
        {"checks": [c.to_dict() for c in res.checks], "metrics": res.metrics, "limitations": res.limitations}
    )
    print(json.dumps(payload, indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
