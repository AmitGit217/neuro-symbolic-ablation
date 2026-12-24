"""Deterministic interpreter with type checks and primitive-operation counting."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Sequence

from benchmark.dsl import BASE_NAMES, PrimitiveError, apply_primitive
from benchmark.types import freeze_list


@dataclass
class ExecutionStats:
    primitive_ops: int = 0
    programs_executed: int = 0


@dataclass
class Interpreter:
    stats: ExecutionStats = field(default_factory=ExecutionStats)

    def execute(self, program: Sequence[str], values: Sequence[int]) -> list[int]:
        current = list(freeze_list(values))
        self.stats.programs_executed += 1
        for name in program:
            if name not in BASE_NAMES:
                raise PrimitiveError(f"unknown primitive {name!r}")
            current = apply_primitive(name, current)
            self.stats.primitive_ops += 1
        return current

    def execute_many(
        self, program: Sequence[str], inputs: Sequence[Sequence[int]]
    ) -> list[list[int]]:
        return [self.execute(program, x) for x in inputs]


_DEFAULT = Interpreter()


def execute(program: Sequence[str], values: Sequence[int]) -> list[int]:
    return _DEFAULT.execute(program, values)


def run_base(program: Sequence[str], values: Sequence[int]) -> list[int]:
    """Stateless helper used by the generator. Does not touch the default counter."""
    current = list(freeze_list(values))
    for name in program:
        current = apply_primitive(name, current)
    return current
