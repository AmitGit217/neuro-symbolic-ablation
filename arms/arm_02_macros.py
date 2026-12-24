"""A2: A1 plus independently validated two-operation macros."""

from __future__ import annotations

from arms.base import ArmContext, ArmResult
from experiments.engine import run_symbolic_phase2


def run_arm(ctx: ArmContext) -> ArmResult:
    return run_symbolic_phase2(
        "A2",
        ctx,
        use_macros=True,
        require_validation=ctx.require_validation,
    )


def run_support_only(ctx: ArmContext) -> ArmResult:
    """A2 validation ablation: macros from support-consistent programs only."""
    return run_symbolic_phase2(
        "A2_support_only",
        ctx,
        use_macros=True,
        require_validation=False,
    )
