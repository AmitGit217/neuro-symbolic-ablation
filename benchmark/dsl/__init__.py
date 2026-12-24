"""Five compositional DSL families plus the original list-DSL public API."""

from __future__ import annotations

from benchmark.dsl.arithmetic import ArithmeticDSL
from benchmark.dsl.base import DSL, PrimitiveError
from benchmark.dsl.fsm import FsmDSL
from benchmark.dsl.grids import GridsDSL
from benchmark.dsl.lists import (
    BASE_NAMES,
    IDIOMS,
    PRIMITIVE_DOCS,
    PRIMITIVES,
    ListsDSL,
    apply_primitive,
)
from benchmark.dsl.strings import StringsDSL

FAMILY_NAMES: tuple[str, ...] = ("lists", "arithmetic", "strings", "grids", "fsm")

_REGISTRY: dict[str, DSL] = {
    "lists": ListsDSL(),
    "arithmetic": ArithmeticDSL(),
    "strings": StringsDSL(),
    "grids": GridsDSL(),
    "fsm": FsmDSL(),
}


def get_dsl(name: str | None = None) -> DSL:
    key = "lists" if not name else str(name)
    if key not in _REGISTRY:
        raise KeyError(f"unknown DSL family {name!r}")
    return _REGISTRY[key]


def all_dsls() -> tuple[DSL, ...]:
    return tuple(_REGISTRY[name] for name in FAMILY_NAMES)


__all__ = [
    "BASE_NAMES",
    "FAMILY_NAMES",
    "IDIOMS",
    "PRIMITIVE_DOCS",
    "PRIMITIVES",
    "DSL",
    "PrimitiveError",
    "all_dsls",
    "apply_primitive",
    "get_dsl",
]
