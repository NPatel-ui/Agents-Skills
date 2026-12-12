"""Standalone CLI wrapper for data leakage detection."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from auditor.config import load_config
from auditor.io import load_dataframe
from auditor.leakage import audit_leakage
from auditor.schema import sanitize_for_json
from auditor.utils.validation import parse_id_columns


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Detect tabular, split, temporal, group, and AST leakage.")
    parser.add_argument("--train", help="Path to training dataset")
    parser.add_argument("--test", help="Path to test dataset")
    parser.add_argument("--target", help="Target column name")
    parser.add_argument("--task", default="classification", choices=["classification", "regression"])
    parser.add_argument("--id-columns", help="Comma-separated ID columns")
    parser.add_argument("--group-column", help="Group column name")
    parser.add_argument("--time-column", help="Timestamp column name")
    parser.add_argument("--code", nargs="*", help="Python source files for AST static analysis")
    parser.add_argument("--config", help="Path to YAML/JSON config file")
    args = parser.parse_args(argv)

    cfg = load_config(args.config)
    train_df = load_dataframe(args.train) if args.train else None
    test_df = load_dataframe(args.test) if args.test else None

    res = audit_leakage(
        train_df=train_df,
        test_df=test_df,
        target_col=args.target,
        task_type=args.task,
        id_columns=parse_id_columns(args.id_columns),
        group_column=args.group_column,
        time_column=args.time_column,
        source_paths=args.code,
        config=cfg,
    )
    payload = sanitize_for_json(
        {"checks": [c.to_dict() for c in res.checks], "metrics": res.metrics, "limitations": res.limitations}
    )
    print(json.dumps(payload, indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
