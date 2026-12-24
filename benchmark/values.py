"""Hashable, JSON-serializable value helpers shared by every DSL family."""

from __future__ import annotations

from typing import Any


def freeze_value(value: Any) -> Any:
    """Convert nested lists to tuples so values can be used as set keys."""
    if isinstance(value, list):
        return tuple(freeze_value(v) for v in value)
    if isinstance(value, tuple):
        return tuple(freeze_value(v) for v in value)
    if isinstance(value, bool):
        return int(value)
    return value


def thaw_value(value: Any) -> Any:
    """Convert frozen tuples back to lists. Strings and ints stay unchanged."""
    if isinstance(value, tuple):
        return [thaw_value(v) for v in value]
    if isinstance(value, list):
        return [thaw_value(v) for v in value]
    return value


def clone_value(value: Any) -> Any:
    """Deep-copy a DSL value into a mutable working representation."""
    if isinstance(value, str):
        return value
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return int(value)
    if isinstance(value, tuple):
        return [clone_value(v) for v in value]
    if isinstance(value, list):
        return [clone_value(v) for v in value]
    return value


def jsonable(value: Any) -> Any:
    if isinstance(value, tuple):
        return [jsonable(v) for v in value]
    if isinstance(value, list):
        return [jsonable(v) for v in value]
    return value


def values_equal(left: Any, right: Any) -> bool:
    return freeze_value(left) == freeze_value(right)


def flatten_numbers(value: Any) -> list[float]:
    """Flatten a DSL value into a numeric sequence for neural features."""
    if isinstance(value, bool):
        return [float(int(value))]
    if isinstance(value, (int, float)):
        return [float(value)]
    if isinstance(value, str):
        return [float(ord(ch)) for ch in value]
    if isinstance(value, (list, tuple)):
        out: list[float] = []
        for item in value:
            out.extend(flatten_numbers(item))
        return out
    return [0.0]
