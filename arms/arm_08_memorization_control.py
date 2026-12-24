"""A8: task-id memorization diagnostic. Reported separately from few-shot arms."""

from __future__ import annotations

from arms.base import ArmContext, ArmResult
from experiments.engine import run_a8_phase2


def run_arm(ctx: ArmContext) -> ArmResult:
    return run_a8_phase2(ctx)
