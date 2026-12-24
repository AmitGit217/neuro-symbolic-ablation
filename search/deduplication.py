"""Canonical syntactic deduplication and optional independent-probe behavioral dedup."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Sequence

from benchmark.interpreter import run_base
from library.library import Library


def default_probes() -> list[list[int]]:
    """Independent probes. These are not task support, validation, or test examples."""
    return [
        [1, -2, 3, 0],
        [4, 4, -1, 2, 5],
        [-3, 0, 6, -6, 1, 2],
        [2, -5, 2, 7, -1, 0, 3],
    ]


@dataclass
class Deduper:
    library: Library
    syntactic: bool = True
    behavioral: bool = False
    probes: list[list[int]] = field(default_factory=default_probes)
    seen_syntax: dict[tuple[str, ...], tuple[int, ...]] = field(default_factory=dict)
    seen_behavior: dict[tuple, tuple[int, ...]] = field(default_factory=dict)
    duplicates_removed: int = 0
    unique_states: int = 0
    dedup_compute: int = 0

    def canonical_syntax(self, program: Sequence[int]) -> tuple[str, ...]:
        return self.library.expand(program)

    def behavior_key(self, program: Sequence[int]) -> tuple:
        expansion = self.library.expand(program)
        outs = []
        for probe in self.probes:
            outs.append(tuple(run_base(expansion, list(probe))))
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
                # Keep the first representative; drop later behavioral duplicates.
                self.duplicates_removed += 1
                return False
            if previous_b is None:
                self.seen_behavior[bkey] = frozen
        self.unique_states += 1
        return True
