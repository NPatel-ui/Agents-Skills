"""Standalone CLI wrapper for dataset quality auditing."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from auditor.config import load_config
from auditor.dataset import audit_dataset
from auditor.io import load_dataframe
from auditor.schema import sanitize_for_json


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Audit dataset quality and distributions.")
    parser.add_argument("--data", required=True, help="Path to dataset (.csv, .xlsx, .parquet)")
    parser.add_argument("--target", help="Target column name")
    parser.add_argument("--task", default="auto", choices=["auto", "classification", "regression"])
    parser.add_argument("--output-dir", help="Optional output directory for plots")
    parser.add_argument("--config", help="Path to YAML/JSON config file")
    parser.add_argument("--sample-size", type=int, help="Max rows for profiling")
    parser.add_argument("--seed", type=int, help="Random seed")
    args = parser.parse_args(argv)

    cfg = load_config(args.config, overrides={"sample_size": args.sample_size, "seed": args.seed})
    df = load_dataframe(args.data)
    res = audit_dataset(
        df,
        config=cfg,
        target_col=args.target,
        task_type=None if args.task == "auto" else args.task,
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
