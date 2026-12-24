"""Base primitives plus versioned macros, bound to one DSL family."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Sequence

from benchmark.dsl import get_dsl
from benchmark.interpreter import ExecutionStats
from benchmark.values import clone_value


@dataclass
class MacroRecord:
    name: str
    expansion: tuple[str, ...]
    contributing_tasks: tuple[str, ...]
    task_count: int
    version: int


@dataclass
class Library:
    dsl_name: str = "lists"
    names: list[str] = field(default_factory=list)
    expansions: list[tuple[str, ...]] = field(default_factory=list)
    macros: list[MacroRecord] = field(default_factory=list)
    version: int = 0
    stats: ExecutionStats = field(default_factory=ExecutionStats)

    def __post_init__(self) -> None:
        dsl = get_dsl(self.dsl_name)
        if not self.names:
            self.names = list(dsl.primitive_names)
        if not self.expansions:
            self.expansions = [(name,) for name in self.names]

    def clone(self) -> "Library":
        copied = Library(
            dsl_name=self.dsl_name,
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

    def run_symbol(self, symbol: int, values: Any) -> Any:
        dsl = get_dsl(self.dsl_name)
        current = dsl.clone(values)
        for name in self.expansions[symbol]:
            current = dsl.apply(name, current)
            self.stats.primitive_ops += 1
        return current

    def run(self, program: Sequence[int], values: Any) -> Any:
        current = clone_value(values)
        self.stats.programs_executed += 1
        for symbol in program:
            current = self.run_symbol(symbol, current)
        return current

    def run_names(self, program: Sequence[str], values: Any) -> Any:
        indices = [self.names.index(name) for name in program]
        return self.run(indices, values)
