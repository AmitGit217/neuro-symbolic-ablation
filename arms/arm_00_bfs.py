"""A0: uninformed BFS exact-match baseline."""

from __future__ import annotations

from arms.base import ArmContext, ArmResult
from experiments.engine import run_symbolic_phase2


def run_arm(ctx: ArmContext) -> ArmResult:
    return run_symbolic_phase2("A0", ctx, use_bfs=True)
