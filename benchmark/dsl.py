"""Explicit primitive definitions for the list-transformation DSL."""

from __future__ import annotations

from typing import Callable, Sequence


class PrimitiveError(ValueError):
    """Raised when a primitive receives an illegal input."""


def _require_int_list(name: str, values: Sequence[int]) -> list[int]:
    if not isinstance(values, (list, tuple)):
        raise PrimitiveError(f"{name} expects a list of ints, got {type(values)!r}")
    out: list[int] = []
    for i, v in enumerate(values):
        if isinstance(v, bool) or not isinstance(v, int):
            raise PrimitiveError(f"{name} expects ints, index {i} is {v!r}")
        out.append(int(v))
    return out


def p_add1(x: Sequence[int]) -> list[int]:
    xs = _require_int_list("add1", x)
    return [v + 1 for v in xs]


def p_sub1(x: Sequence[int]) -> list[int]:
    xs = _require_int_list("sub1", x)
    return [v - 1 for v in xs]


def p_mul2(x: Sequence[int]) -> list[int]:
    xs = _require_int_list("mul2", x)
    return [v * 2 for v in xs]


def p_neg(x: Sequence[int]) -> list[int]:
    xs = _require_int_list("neg", x)
    return [-v for v in xs]


def p_abs(x: Sequence[int]) -> list[int]:
    xs = _require_int_list("abs", x)
    return [abs(v) for v in xs]


def p_sq(x: Sequence[int]) -> list[int]:
    xs = _require_int_list("sq", x)
    return [v * v for v in xs]


def p_reverse(x: Sequence[int]) -> list[int]:
    xs = _require_int_list("reverse", x)
    return xs[::-1]


def p_sort_asc(x: Sequence[int]) -> list[int]:
    xs = _require_int_list("sort_asc", x)
    return sorted(xs)


def p_sort_desc(x: Sequence[int]) -> list[int]:
    xs = _require_int_list("sort_desc", x)
    return sorted(xs, reverse=True)


def p_drop_first(x: Sequence[int]) -> list[int]:
    xs = _require_int_list("drop_first", x)
    return xs[1:]


def p_drop_last(x: Sequence[int]) -> list[int]:
    xs = _require_int_list("drop_last", x)
    return xs[:-1]


def p_filter_pos(x: Sequence[int]) -> list[int]:
    xs = _require_int_list("filter_pos", x)
    return [v for v in xs if v > 0]


def p_filter_even(x: Sequence[int]) -> list[int]:
    xs = _require_int_list("filter_even", x)
    return [v for v in xs if v % 2 == 0]


def p_cumsum(x: Sequence[int]) -> list[int]:
    xs = _require_int_list("cumsum", x)
    out: list[int] = []
    total = 0
    for v in xs:
        total += v
        out.append(total)
    return out


def p_diff(x: Sequence[int]) -> list[int]:
    xs = _require_int_list("diff", x)
    return [xs[i + 1] - xs[i] for i in range(len(xs) - 1)]


def p_dedup(x: Sequence[int]) -> list[int]:
    xs = _require_int_list("dedup", x)
    out: list[int] = []
    for v in xs:
        if not out or out[-1] != v:
            out.append(v)
    return out


PRIMITIVES: dict[str, Callable[[Sequence[int]], list[int]]] = {
    "add1": p_add1,
    "sub1": p_sub1,
    "mul2": p_mul2,
    "neg": p_neg,
    "abs": p_abs,
    "sq": p_sq,
    "reverse": p_reverse,
    "sort_asc": p_sort_asc,
    "sort_desc": p_sort_desc,
    "drop_first": p_drop_first,
    "drop_last": p_drop_last,
    "filter_pos": p_filter_pos,
    "filter_even": p_filter_even,
    "cumsum": p_cumsum,
    "diff": p_diff,
    "dedup": p_dedup,
}

BASE_NAMES: tuple[str, ...] = tuple(PRIMITIVES.keys())

PRIMITIVE_DOCS: dict[str, str] = {
    "add1": "Add 1 to every element.",
    "sub1": "Subtract 1 from every element.",
    "mul2": "Multiply every element by 2.",
    "neg": "Negate every element.",
    "abs": "Replace every element by its absolute value.",
    "sq": "Square every element.",
    "reverse": "Reverse the list.",
    "sort_asc": "Sort ascending.",
    "sort_desc": "Sort descending.",
    "drop_first": "Drop the first element. Empty input stays empty.",
    "drop_last": "Drop the last element. Empty input stays empty.",
    "filter_pos": "Keep strictly positive elements.",
    "filter_even": "Keep even elements, including 0 and negatives.",
    "cumsum": "Prefix sums.",
    "diff": "Adjacent differences. Length n becomes max(n-1, 0).",
    "dedup": "Drop consecutive duplicates only.",
}


def apply_primitive(name: str, values: Sequence[int]) -> list[int]:
    if name not in PRIMITIVES:
        raise PrimitiveError(f"unknown primitive {name!r}")
    return PRIMITIVES[name](values)
