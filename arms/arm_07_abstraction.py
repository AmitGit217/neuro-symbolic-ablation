"""A7: A3 search plus learned variable-length abstractions, independent of A2 macros."""

from __future__ import annotations

from arms.base import ArmContext, ArmResult
from experiments.engine import run_symbolic_phase2


def run_arm(ctx: ArmContext) -> ArmResult:
    return run_symbolic_phase2(
        "A7",
        ctx,
        use_macros=False,
        require_validation=True,
        deduplicate=True,
        syntactic_dedup=True,
        behavioral_dedup=True,
        use_abstractions=True,
    )
