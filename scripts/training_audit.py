"""Standalone CLI wrapper for AST-based training process auditing."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from auditor.config import load_config
from auditor.schema import sanitize_for_json
from auditor.training import audit_training


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Audit training script pipeline hygiene via AST.")
    parser.add_argument("--code", nargs="*", help="Python training script(s)")
    parser.add_argument("--has-time-column", action="store_true", help="Flag if data is time-ordered")
    parser.add_argument("--is-imbalanced", action="store_true", help="Flag if classification target is imbalanced")
    parser.add_argument("--config", help="Path to YAML/JSON config file")
    args = parser.parse_args(argv)

    cfg = load_config(args.config)
    res = audit_training(
        source_paths=args.code,
        has_time_column=args.has_time_column,
        is_imbalanced=args.is_imbalanced,
        config=cfg,
    )
    payload = sanitize_for_json(
        {"checks": [c.to_dict() for c in res.checks], "metrics": res.metrics, "limitations": res.limitations}
    )
    print(json.dumps(payload, indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
