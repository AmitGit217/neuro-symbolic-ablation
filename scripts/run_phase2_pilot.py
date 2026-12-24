#!/usr/bin/env python3
"""Run the Phase 2 pilot. Results are labeled PILOT — NOT FINAL BENCHMARK."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.runner import main

if __name__ == "__main__":
    raise SystemExit(main())
