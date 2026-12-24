"""A5: A3 plus neural guidance. The symbolic search algorithm is unchanged."""

from __future__ import annotations

from arms.base import ArmContext, ArmResult
from experiments.engine import run_symbolic_phase2


def run_arm(ctx: ArmContext) -> ArmResult:
    return run_symbolic_phase2(
        "A5",
        ctx,
        use_macros=True,
        require_validation=True,
        deduplicate=True,
        syntactic_dedup=True,
        behavioral_dedup=True,
        use_guidance=True,
        daydream_mode="none",
    )
