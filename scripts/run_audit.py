"""Standalone CLI wrapper for the full ML Model Auditor orchestrator."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from auditor.orchestrator import main as orchestrator_main

if __name__ == "__main__":
    sys.exit(orchestrator_main())
