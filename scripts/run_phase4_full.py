#!/usr/bin/env python3
"""Run the frozen Phase 4 full evaluation."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.phase4 import run_phase4  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description="Run frozen Phase 4 evaluation.")
    parser.add_argument("--output", default=str(ROOT / "outputs" / "phase4_full"))
    parser.add_argument("--workers", type=int, default=None)
    parser.add_argument("--seeds", default=None, help="Comma-separated evaluation seeds")
    parser.add_argument("--arms", default=None, help="Comma-separated arm ids")
    parser.add_argument("--skip-ablations", action="store_true")
    parser.add_argument("--skip-conditions", action="store_true")
    parser.add_argument("--skip-budget-curves", action="store_true")
    args = parser.parse_args()
    seeds = None if not args.seeds else [int(x) for x in args.seeds.split(",") if x]
    arms = None if not args.arms else [x.strip() for x in args.arms.split(",") if x.strip()]
    run_phase4(
        output_dir=args.output,
        workers=args.workers,
        seeds=seeds,
        arms=arms,
        include_ablations=not args.skip_ablations,
        include_conditions=not args.skip_conditions,
        include_budget_curves=not args.skip_budget_curves,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
