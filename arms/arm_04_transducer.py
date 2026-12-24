"""A4: support-conditioned neural transducer baseline."""

from __future__ import annotations

from arms.base import ArmContext, ArmResult
from experiments.engine import run_a4_phase2


def run_arm(ctx: ArmContext) -> ArmResult:
    return run_a4_phase2(ctx)
