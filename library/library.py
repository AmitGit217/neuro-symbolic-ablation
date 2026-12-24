"""Base primitives plus versioned macros."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Sequence

from benchmark.dsl import BASE_NAMES, apply_primitive
from benchmark.interpreter import ExecutionStats


@dataclass
class MacroRecord:
    name: str
    expansion: tuple[str, ...]
    contributing_tasks: tuple[str, ...]
    task_count: int
    version: int


@dataclass
class Library:
    names: list[str] = field(default_factory=lambda: list(BASE_NAMES))
    expansions: list[tuple[str, ...]] = field(
        default_factory=lambda: [(name,) for name in BASE_NAMES]
    )
    macros: list[MacroRecord] = field(default_factory=list)
    version: int = 0
    stats: ExecutionStats = field(default_factory=ExecutionStats)

    def clone(self) -> "Library":
        copied = Library(
            names=list(self.names),
            expansions=list(self.expansions),
            macros=list(self.macros),
            version=self.version,
        )
        return copied

    def add_macro(
        self,
        expansion: Sequence[str],
        contributing_tasks: Sequence[str],
        task_count: int,
        name_prefix: str = "M",
    ) -> str | None:
        frozen = tuple(expansion)
        if frozen in self.expansions:
            return None
        name = f"{name_prefix}[" + ">".join(frozen) + "]"
        if name in self.names:
            return None
        self.version += 1
        self.names.append(name)
        self.expansions.append(frozen)
        self.macros.append(
            MacroRecord(
                name=name,
                expansion=frozen,
                contributing_tasks=tuple(contributing_tasks),
                task_count=int(task_count),
                version=self.version,
            )
        )
        return name

    def add_abstraction(
        self,
        expansion: Sequence[str],
        contributing_tasks: Sequence[str],
        task_count: int,
    ) -> str | None:
        """Add a variable-length reusable abstraction discovered by A7."""
        return self.add_macro(
            expansion,
            contributing_tasks=contributing_tasks,
            task_count=task_count,
            name_prefix="A",
        )

    def expand(self, program: Sequence[int]) -> tuple[str, ...]:
        out: list[str] = []
        for symbol in program:
            out.extend(self.expansions[symbol])
        return tuple(out)

    def expand_names(self, program: Sequence[str]) -> tuple[str, ...]:
        out: list[str] = []
        for name in program:
            idx = self.names.index(name)
            out.extend(self.expansions[idx])
        return tuple(out)

    def run_symbol(self, symbol: int, values: list[int]) -> list[int]:
        current = list(values)
        for name in self.expansions[symbol]:
            current = apply_primitive(name, current)
            self.stats.primitive_ops += 1
        return current

    def run(self, program: Sequence[int], values: Sequence[int]) -> list[int]:
        current = list(values)
        self.stats.programs_executed += 1
        for symbol in program:
            current = self.run_symbol(symbol, current)
        return current

    def run_names(self, program: Sequence[str], values: Sequence[int]) -> list[int]:
        indices = [self.names.index(name) for name in program]
        return self.run(indices, values)
