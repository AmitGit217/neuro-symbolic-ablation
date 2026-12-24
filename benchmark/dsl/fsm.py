"""Family 5: finite-state and sequence-processing transformations."""

from __future__ import annotations

import random
from typing import Any, Callable, Sequence

from benchmark.dsl.base import DSL, PrimitiveError

VALUE_CAP = 400
SYMBOL_MAX = 7


def _require_seq(name: str, values: Sequence[int]) -> list[int]:
    if not isinstance(values, (list, tuple)):
        raise PrimitiveError(f"{name} expects a sequence of ints, got {type(values)!r}")
    out: list[int] = []
    for i, v in enumerate(values):
        if isinstance(v, bool) or not isinstance(v, int):
            raise PrimitiveError(f"{name} expects ints, index {i} is {v!r}")
        out.append(int(v))
    return out


def p_running_parity(x: Sequence[int]) -> list[int]:
    xs = _require_seq("running_parity", x)
    out: list[int] = []
    state = 0
    for v in xs:
        state ^= v & 1
        out.append(state)
    return out


def p_toggle_on_zero(x: Sequence[int]) -> list[int]:
    xs = _require_seq("toggle_on_zero", x)
    out: list[int] = []
    state = 0
    for v in xs:
        if v == 0:
            state ^= 1
        out.append(state)
    return out


def p_latch_max(x: Sequence[int]) -> list[int]:
    xs = _require_seq("latch_max", x)
    if not xs:
        return []
    out: list[int] = []
    best = xs[0]
    for v in xs:
        best = max(best, v)
        out.append(best)
    return out


def p_latch_min(x: Sequence[int]) -> list[int]:
    xs = _require_seq("latch_min", x)
    if not xs:
        return []
    out: list[int] = []
    best = xs[0]
    for v in xs:
        best = min(best, v)
        out.append(best)
    return out


def p_run_length(x: Sequence[int]) -> list[int]:
    xs = _require_seq("run_length", x)
    if not xs:
        return []
    out: list[int] = []
    prev = xs[0]
    count = 1
    for v in xs[1:]:
        if v == prev:
            count += 1
        else:
            out.extend([prev, count])
            prev = v
            count = 1
    out.extend([prev, count])
    return out


def p_running_sum_mod(x: Sequence[int]) -> list[int]:
    xs = _require_seq("running_sum_mod", x)
    out: list[int] = []
    total = 0
    for v in xs:
        total = (total + v) % 5
        out.append(total)
    return out


def p_threshold_trigger(x: Sequence[int]) -> list[int]:
    xs = _require_seq("threshold_trigger", x)
    out: list[int] = []
    armed = 0
    for v in xs:
        if abs(v) >= 3:
            armed = 1
        out.append(armed)
    return out


def p_window_sum3(x: Sequence[int]) -> list[int]:
    xs = _require_seq("window_sum3", x)
    out: list[int] = []
    for i in range(len(xs)):
        window = xs[max(0, i - 2) : i + 1]
        out.append(sum(window))
    return out


def p_diff(x: Sequence[int]) -> list[int]:
    xs = _require_seq("diff", x)
    if not xs:
        return []
    return [xs[0]] + [xs[i] - xs[i - 1] for i in range(1, len(xs))]


def p_abs(x: Sequence[int]) -> list[int]:
    return [abs(v) for v in _require_seq("abs", x)]


def p_cummax_reset(x: Sequence[int]) -> list[int]:
    xs = _require_seq("cummax_reset", x)
    out: list[int] = []
    best = 0
    for v in xs:
        if v < 0:
            best = 0
        else:
            best = max(best, v)
        out.append(best)
    return out


def p_count_nonzero(x: Sequence[int]) -> list[int]:
    xs = _require_seq("count_nonzero", x)
    out: list[int] = []
    count = 0
    for v in xs:
        if v != 0:
            count += 1
        out.append(count)
    return out


def p_hold_repeat(x: Sequence[int]) -> list[int]:
    xs = _require_seq("hold_repeat", x)
    if not xs:
        return []
    out = [xs[0]]
    held = xs[0]
    for v in xs[1:]:
        if v == out[-1] or v == held:
            out.append(held)
        else:
            held = v
            out.append(v)
    return out


def p_rising_edge(x: Sequence[int]) -> list[int]:
    xs = _require_seq("rising_edge", x)
    if not xs:
        return []
    out = [0]
    for i in range(1, len(xs)):
        out.append(1 if xs[i] > xs[i - 1] else 0)
    return out


def p_mod3(x: Sequence[int]) -> list[int]:
    return [v % 3 for v in _require_seq("mod3", x)]


def p_clip_symbol(x: Sequence[int]) -> list[int]:
    return [max(-SYMBOL_MAX, min(SYMBOL_MAX, v)) for v in _require_seq("clip_symbol", x)]


PRIMITIVES: dict[str, Callable[[Sequence[int]], list[int]]] = {
    "running_parity": p_running_parity,
    "toggle_on_zero": p_toggle_on_zero,
    "latch_max": p_latch_max,
    "latch_min": p_latch_min,
    "run_length": p_run_length,
    "running_sum_mod": p_running_sum_mod,
    "threshold_trigger": p_threshold_trigger,
    "window_sum3": p_window_sum3,
    "diff": p_diff,
    "abs": p_abs,
    "cummax_reset": p_cummax_reset,
    "count_nonzero": p_count_nonzero,
    "hold_repeat": p_hold_repeat,
    "rising_edge": p_rising_edge,
    "mod3": p_mod3,
    "clip_symbol": p_clip_symbol,
}

PRIMITIVE_DOCS = {
    "running_parity": "Emit the running XOR of input parities.",
    "toggle_on_zero": "Toggle a 0/1 latch whenever a zero is read.",
    "latch_max": "Emit the running maximum.",
    "latch_min": "Emit the running minimum.",
    "run_length": "Replace the sequence by value/count pairs.",
    "running_sum_mod": "Running sum modulo 5.",
    "threshold_trigger": "Latch to 1 after any |value| >= 3.",
    "window_sum3": "Sum of the current value and up to two predecessors.",
    "diff": "Keep the first value, then adjacent differences.",
    "abs": "Absolute value of every symbol.",
    "cummax_reset": "Running max of non-negative values; negatives reset to 0.",
    "count_nonzero": "Running count of nonzero symbols.",
    "hold_repeat": "Hold the previous emitted symbol across repeats.",
    "rising_edge": "1 when the sequence strictly increases, else 0.",
    "mod3": "Map every symbol to value modulo 3.",
    "clip_symbol": "Clip every symbol into [-7, 7].",
}

IDIOMS = (
    ("abs", "latch_max"),
    ("clip_symbol", "running_parity"),
    ("mod3", "toggle_on_zero"),
    ("diff", "rising_edge"),
    ("window_sum3", "threshold_trigger"),
    ("count_nonzero", "running_sum_mod"),
    ("latch_min", "abs"),
    ("hold_repeat", "run_length"),
)


class FsmDSL(DSL):
    name = "fsm"
    family = "fsm"
    value_kind = "int_sequence"
    value_cap = VALUE_CAP
    composition_rules = (
        "Values are bounded integer/symbol sequences. Every primitive maps a sequence to a "
        "sequence. Stateful ops (parity, latches, triggers, run-length) are deterministic "
        "and total. Run-length encoding may change length. Depth is program length."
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
        return tuple(_require_seq("fsm", value))

    def sample_input(
        self,
        rng: random.Random,
        length_range: tuple[int, int],
        value_range: int,
    ) -> Any:
        length = rng.randint(*length_range)
        radius = max(1, value_range)
        return [rng.randint(-radius, radius) for _ in range(length)]

    def is_acceptable_output(self, value: Any) -> bool:
        if not isinstance(value, (list, tuple)) or len(value) == 0:
            return False
        return all(isinstance(v, int) and not isinstance(v, bool) and abs(v) <= self.value_cap for v in value)

    def probes(self) -> list[Any]:
        return [
            [0, 1, 0, 1],
            [1, 1, 2, 2, 2, 3],
            [-2, 0, 3, -3, 1],
            [4, 4, 4, 1],
            [0, 0, 0],
            [2, -1, 2, -1, 5],
            [7, 6, 5, 4],
            [-3, -3, 0, 3],
            [1, 2, 3, 2, 1],
            [0, 5, 0, 5, 0],
        ]

    def clone(self, value: Any) -> Any:
        return list(self.validate(value))
