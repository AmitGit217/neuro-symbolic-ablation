"""A3: A2 plus search-state deduplication."""

from __future__ import annotations

from arms.base import ArmContext, ArmResult
from experiments.engine import run_symbolic_phase2


def run_arm(ctx: ArmContext) -> ArmResult:
    return run_symbolic_phase2(
        "A3",
        ctx,
        use_macros=True,
        require_validation=True,
        deduplicate=True,
        syntactic_dedup=ctx.syntactic_dedup,
        behavioral_dedup=ctx.behavioral_dedup,
    )


def run_dedup_none(ctx: ArmContext) -> ArmResult:
    return run_symbolic_phase2(
        "A3_dedup_none",
        ctx,
        use_macros=True,
        require_validation=True,
        deduplicate=False,
    )


def run_dedup_syntactic(ctx: ArmContext) -> ArmResult:
    return run_symbolic_phase2(
        "A3_dedup_syntactic",
        ctx,
        use_macros=True,
        require_validation=True,
        deduplicate=True,
        syntactic_dedup=True,
        behavioral_dedup=False,
    )


def run_dedup_behavioral(ctx: ArmContext) -> ArmResult:
    return run_symbolic_phase2(
        "A3_dedup_behavioral",
        ctx,
        use_macros=True,
        require_validation=True,
        deduplicate=True,
        syntactic_dedup=True,
        behavioral_dedup=True,
    )
