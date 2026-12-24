"""A6: A5 plus synthetic daydreaming, with four required controls."""

from __future__ import annotations

from arms.base import ArmContext, ArmResult
from experiments.engine import run_symbolic_phase2
from neural.daydreaming import DAYDREAM_CONTROLS


def _run(ctx: ArmContext, mode: str, arm_id: str) -> ArmResult:
    if mode not in DAYDREAM_CONTROLS:
        raise ValueError(f"unknown daydream control {mode}")
    return run_symbolic_phase2(
        arm_id,
        ctx,
        use_macros=True,
        require_validation=True,
        deduplicate=True,
        syntactic_dedup=True,
        behavioral_dedup=True,
        use_guidance=True,
        daydream_mode=mode,
    )


def run_arm(ctx: ArmContext) -> ArmResult:
    mode = ctx.daydream_mode if ctx.daydream_mode != "none" else "library"
    return _run(ctx, mode, "A6")


def run_control(ctx: ArmContext, mode: str) -> ArmResult:
    arm_id = "A5" if mode == "none" else f"A6_{mode}"
    return _run(ctx, mode, arm_id)
