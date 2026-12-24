"""Canonical syntactic deduplication and optional independent-probe behavioral dedup."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Sequence

from benchmark.dsl import get_dsl
from benchmark.interpreter import run_base
from benchmark.values import freeze_value
from library.library import Library


def default_probes(dsl_name: str = "lists") -> list[Any]:
    """Independent probes. These are not task support, validation, or test examples."""
    if dsl_name == "lists":
        return [
            [1, -2, 3, 0],
            [4, 4, -1, 2, 5],
            [-3, 0, 6, -6, 1, 2],
            [2, -5, 2, 7, -1, 0, 3],
        ]
    return list(get_dsl(dsl_name).probes()[:4])


@dataclass
class Deduper:
    library: Library
    syntactic: bool = True
    behavioral: bool = False
    probes: list[Any] = field(default_factory=list)
    seen_syntax: dict[tuple[str, ...], tuple[int, ...]] = field(default_factory=dict)
    seen_behavior: dict[tuple, tuple[int, ...]] = field(default_factory=dict)
    duplicates_removed: int = 0
    unique_states: int = 0
    dedup_compute: int = 0

    def __post_init__(self) -> None:
        if not self.probes:
            self.probes = default_probes(self.library.dsl_name)

    def canonical_syntax(self, program: Sequence[int]) -> tuple[str, ...]:
        return self.library.expand(program)

    def behavior_key(self, program: Sequence[int]) -> tuple:
        expansion = self.library.expand(program)
        outs = []
        for probe in self.probes:
            outs.append(freeze_value(run_base(expansion, probe, dsl_name=self.library.dsl_name)))
            self.dedup_compute += 1
        return tuple(outs)

    def accept(self, program: Sequence[int]) -> bool:
        frozen = tuple(program)
        if self.syntactic:
            key = self.canonical_syntax(frozen)
            previous = self.seen_syntax.get(key)
            if previous is not None and previous != frozen:
                self.duplicates_removed += 1
                return False
            if previous is None:
                self.seen_syntax[key] = frozen
        if self.behavioral:
            bkey = self.behavior_key(frozen)
            previous_b = self.seen_behavior.get(bkey)
            if previous_b is not None and previous_b != frozen:
                self.duplicates_removed += 1
                return False
            if previous_b is None:
                self.seen_behavior[bkey] = frozen
        self.unique_states += 1
        return True
