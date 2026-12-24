"""Shared DSL interface used by all five compositional families."""

from __future__ import annotations

import random
from abc import ABC, abstractmethod
from typing import Any, Sequence

from benchmark.values import clone_value, freeze_value


class PrimitiveError(ValueError):
    """Raised when a primitive receives an illegal input or name."""


class DSL(ABC):
    """Every family exposes primitives, a deterministic interpreter, and generators."""

    name: str
    family: str
    value_kind: str
    composition_rules: str
    value_cap: int

    @property
    @abstractmethod
    def primitive_names(self) -> tuple[str, ...]:
        raise NotImplementedError

    @property
    @abstractmethod
    def primitive_docs(self) -> dict[str, str]:
        raise NotImplementedError

    @property
    @abstractmethod
    def idioms(self) -> tuple[tuple[str, str], ...]:
        raise NotImplementedError

    @abstractmethod
    def apply(self, name: str, value: Any) -> Any:
        raise NotImplementedError

    @abstractmethod
    def validate(self, value: Any) -> Any:
        """Return a frozen canonical value or raise PrimitiveError."""
        raise NotImplementedError

    @abstractmethod
    def sample_input(
        self,
        rng: random.Random,
        length_range: tuple[int, int],
        value_range: int,
    ) -> Any:
        raise NotImplementedError

    @abstractmethod
    def is_acceptable_output(self, value: Any) -> bool:
        raise NotImplementedError

    @abstractmethod
    def probes(self) -> list[Any]:
        raise NotImplementedError

    def clone(self, value: Any) -> Any:
        return clone_value(self.validate(value))

    def freeze(self, value: Any) -> Any:
        return freeze_value(self.validate(value))

    def execute(self, program: Sequence[str], value: Any) -> Any:
        current = self.clone(value)
        for name in program:
            current = self.apply(name, current)
        return current

    def signature(
        self, program: Sequence[str], probes: Sequence[Any] | None = None
    ) -> tuple[Any, ...] | None:
        outs: list[Any] = []
        for probe in probes if probes is not None else self.probes():
            try:
                result = self.execute(program, probe)
            except (PrimitiveError, ValueError, TypeError, ZeroDivisionError):
                return None
            if not self.is_acceptable_output(result):
                return None
            outs.append(self.freeze(result))
        return tuple(outs)

    def describe(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "family": self.family,
            "value_kind": self.value_kind,
            "n_primitives": len(self.primitive_names),
            "primitives": list(self.primitive_names),
            "composition_rules": self.composition_rules,
            "value_cap": self.value_cap,
            "idioms": [list(pair) for pair in self.idioms],
        }
