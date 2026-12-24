"""Family 2: overflow-safe integer and arithmetic expressions on pairs."""

from __future__ import annotations

import random
from typing import Any, Callable

from benchmark.dsl.base import DSL, PrimitiveError

VALUE_CAP = 10_000
CLAMP = 64


def _require_pair(name: str, value: Any) -> tuple[int, int]:
    if isinstance(value, int) and not isinstance(value, bool):
        return int(value), 0
    if not isinstance(value, (list, tuple)) or len(value) != 2:
        raise PrimitiveError(f"{name} expects an integer pair, got {value!r}")
    a, b = value
    if isinstance(a, bool) or isinstance(b, bool) or not isinstance(a, int) or not isinstance(b, int):
        raise PrimitiveError(f"{name} expects ints, got {value!r}")
    return int(a), int(b)


def _clip(v: int) -> int:
    if v > VALUE_CAP:
        return VALUE_CAP
    if v < -VALUE_CAP:
        return -VALUE_CAP
    return int(v)


def _pair(a: int, b: int) -> tuple[int, int]:
    return _clip(a), _clip(b)


def p_add1(x: Any) -> tuple[int, int]:
    a, b = _require_pair("add1", x)
    return _pair(a + 1, b)


def p_sub1(x: Any) -> tuple[int, int]:
    a, b = _require_pair("sub1", x)
    return _pair(a - 1, b)


def p_mul2(x: Any) -> tuple[int, int]:
    a, b = _require_pair("mul2", x)
    return _pair(a * 2, b)


def p_neg(x: Any) -> tuple[int, int]:
    a, b = _require_pair("neg", x)
    return _pair(-a, -b)


def p_abs(x: Any) -> tuple[int, int]:
    a, b = _require_pair("abs", x)
    return _pair(abs(a), abs(b))


def p_sq(x: Any) -> tuple[int, int]:
    a, b = _require_pair("sq", x)
    return _pair(a * a, b)


def p_swap(x: Any) -> tuple[int, int]:
    a, b = _require_pair("swap", x)
    return _pair(b, a)


def p_add_pair(x: Any) -> tuple[int, int]:
    a, b = _require_pair("add_pair", x)
    return _pair(a + b, b)


def p_sub_pair(x: Any) -> tuple[int, int]:
    a, b = _require_pair("sub_pair", x)
    return _pair(a - b, b)


def p_mul_pair(x: Any) -> tuple[int, int]:
    a, b = _require_pair("mul_pair", x)
    return _pair(a * b, b)


def p_mod(x: Any) -> tuple[int, int]:
    a, b = _require_pair("mod", x)
    denom = abs(b) if b != 0 else 1
    return _pair(a % denom, b)


def p_bit_and(x: Any) -> tuple[int, int]:
    a, b = _require_pair("bit_and", x)
    return _pair(a & b, b)


def p_bit_or(x: Any) -> tuple[int, int]:
    a, b = _require_pair("bit_or", x)
    return _pair(a | b, b)


def p_bit_xor(x: Any) -> tuple[int, int]:
    a, b = _require_pair("bit_xor", x)
    return _pair(a ^ b, b)


def p_clamp(x: Any) -> tuple[int, int]:
    a, b = _require_pair("clamp", x)
    return _pair(max(-CLAMP, min(CLAMP, a)), max(-CLAMP, min(CLAMP, b)))


def p_max_pair(x: Any) -> tuple[int, int]:
    a, b = _require_pair("max_pair", x)
    return _pair(max(a, b), b)


def p_min_pair(x: Any) -> tuple[int, int]:
    a, b = _require_pair("min_pair", x)
    return _pair(min(a, b), b)


def p_piecewise(x: Any) -> tuple[int, int]:
    a, b = _require_pair("piecewise", x)
    return _pair(a if a > 0 else b, b)


PRIMITIVES: dict[str, Callable[[Any], tuple[int, int]]] = {
    "add1": p_add1,
    "sub1": p_sub1,
    "mul2": p_mul2,
    "neg": p_neg,
    "abs": p_abs,
    "sq": p_sq,
    "swap": p_swap,
    "add_pair": p_add_pair,
    "sub_pair": p_sub_pair,
    "mul_pair": p_mul_pair,
    "mod": p_mod,
    "bit_and": p_bit_and,
    "bit_or": p_bit_or,
    "bit_xor": p_bit_xor,
    "clamp": p_clamp,
    "max_pair": p_max_pair,
    "min_pair": p_min_pair,
    "piecewise": p_piecewise,
}

PRIMITIVE_DOCS = {
    "add1": "Increment the first component.",
    "sub1": "Decrement the first component.",
    "mul2": "Double the first component.",
    "neg": "Negate both components.",
    "abs": "Absolute value of both components.",
    "sq": "Square the first component, overflow-clipped.",
    "swap": "Swap the two components.",
    "add_pair": "Replace the first component by a+b.",
    "sub_pair": "Replace the first component by a-b.",
    "mul_pair": "Replace the first component by a*b, overflow-clipped.",
    "mod": "Replace the first component by a modulo max(|b|, 1).",
    "bit_and": "Bitwise AND of the two components into the first slot.",
    "bit_or": "Bitwise OR of the two components into the first slot.",
    "bit_xor": "Bitwise XOR of the two components into the first slot.",
    "clamp": "Clamp both components into [-64, 64].",
    "max_pair": "Replace the first component by max(a, b).",
    "min_pair": "Replace the first component by min(a, b).",
    "piecewise": "Keep a if a > 0, otherwise replace a by b.",
}

IDIOMS = (
    ("abs", "mul2"),
    ("add_pair", "clamp"),
    ("swap", "sub_pair"),
    ("mod", "add1"),
    ("max_pair", "abs"),
    ("piecewise", "mul2"),
    ("bit_xor", "abs"),
    ("sq", "clamp"),
)


class ArithmeticDSL(DSL):
    name = "arithmetic"
    family = "arithmetic"
    value_kind = "int_pair"
    value_cap = VALUE_CAP
    composition_rules = (
        "Values are integer pairs (a, b). Every primitive maps a pair to a pair, so any "
        "sequence of primitives is well-typed. Arithmetic is overflow-clipped to +/-10000. "
        "Division-like ops use a safe modulus (zero divisor becomes 1). Depth is program length."
    )

    @property
    def primitive_names(self) -> tuple[str, ...]:
        return tuple(PRIMITIVES.keys())

    @property
    def primitive_docs(self) -> dict[str, str]:
        return dict(PRIMITIVE_DOCS)

    @property
    def idioms(self) -> tuple[tuple[str, str], ...]:
        return IDIOMS

    def apply(self, name: str, value: Any) -> Any:
        if name not in PRIMITIVES:
            raise PrimitiveError(f"unknown primitive {name!r}")
        return PRIMITIVES[name](value)

    def validate(self, value: Any) -> Any:
        return _require_pair("arithmetic", value)

    def sample_input(
        self,
        rng: random.Random,
        length_range: tuple[int, int],
        value_range: int,
    ) -> Any:
        _ = length_range
        return (rng.randint(-value_range, value_range), rng.randint(-value_range, value_range))

    def is_acceptable_output(self, value: Any) -> bool:
        try:
            a, b = _require_pair("arithmetic", value)
        except PrimitiveError:
            return False
        return abs(a) <= self.value_cap and abs(b) <= self.value_cap

    def probes(self) -> list[Any]:
        rng = random.Random(1)
        probes = [(0, 0), (1, -1), (-3, 4), (7, 2), (-8, -5), (5, 0)]
        while len(probes) < 40:
            probes.append(
                (rng.randint(-12, 12), rng.randint(-12, 12))
            )
        return probes

    def clone(self, value: Any) -> Any:
        return self.validate(value)
