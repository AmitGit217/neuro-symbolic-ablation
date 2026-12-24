"""Encode and decode DSL values as integer sequences for neural models."""

from __future__ import annotations

from typing import Any, Sequence

from benchmark.values import clone_value, freeze_value

VALUE_OFFSET = 450
N_VALS = 901
# 8x8 grids encode as [KIND, rows, cols] + 64 cells = 67 tokens.
LMAX_OUT = 80
POS_MAX = 96
KIND_LIST = 1
KIND_PAIR = 2
KIND_STRING = 3
KIND_GRID = 4


def infer_dsl(value: Any) -> str:
    """Infer a DSL family from a value when the caller did not pass one.

    Arithmetic pairs are length-2 integer tuples. List/FSM tasks in this
    benchmark use lengths of at least 4, so the pair heuristic is unambiguous
    on the frozen evaluation distributions.
    """
    if isinstance(value, str):
        return "strings"
    if isinstance(value, (list, tuple)) and value and isinstance(value[0], (list, tuple)):
        return "grids"
    if (
        isinstance(value, tuple)
        and len(value) == 2
        and all(isinstance(v, int) and not isinstance(v, bool) for v in value)
    ):
        return "arithmetic"
    return "lists"


def infer_kind(value: Any) -> int:
    if isinstance(value, str):
        return KIND_STRING
    if isinstance(value, (list, tuple)) and value and isinstance(value[0], (list, tuple)):
        return KIND_GRID
    if isinstance(value, (list, tuple)) and len(value) == 2 and all(
        isinstance(v, int) and not isinstance(v, bool) for v in value
    ):
        # Ambiguous with length-2 lists. Callers that know the DSL should pass kind.
        return KIND_LIST
    return KIND_LIST


def encode_value(value: Any, dsl: str | None = None) -> list[int]:
    family = dsl or infer_dsl(value)
    if family == "strings" or isinstance(value, str):
        text = value if isinstance(value, str) else str(value)
        return [KIND_STRING] + [ord(ch) for ch in text]
    if family == "grids" or (
        isinstance(value, (list, tuple)) and value and isinstance(value[0], (list, tuple))
    ):
        grid = [list(row) for row in value]
        rows = len(grid)
        cols = len(grid[0]) if grid else 0
        flat = [int(cell) for row in grid for cell in row]
        return [KIND_GRID, rows, cols] + flat
    if family == "arithmetic":
        pair = list(value) if isinstance(value, (list, tuple)) else [int(value), 0]
        return [KIND_PAIR, int(pair[0]), int(pair[1]) if len(pair) > 1 else 0]
    seq = list(value) if isinstance(value, (list, tuple)) else [int(value)]
    return [KIND_LIST] + [int(v) for v in seq]


def decode_value(tokens: Sequence[int], dsl: str | None = None) -> Any:
    if not tokens:
        if dsl == "strings":
            return ""
        if dsl == "grids":
            return tuple()
        if dsl == "arithmetic":
            return (0, 0)
        return []
    kind = int(tokens[0])
    body = [int(t) for t in tokens[1:]]
    if dsl in {"lists", "fsm"}:
        if kind == KIND_LIST:
            return [int(v) for v in body]
        return [int(t) for t in tokens]
    if dsl == "strings" or kind == KIND_STRING:
        chars = []
        for tok in body:
            code = tok if 0 <= tok <= 0x10FFFF else 63
            chars.append(chr(code))
        return "".join(chars)
    if dsl == "grids" or kind == KIND_GRID:
        if len(body) < 2:
            return tuple()
        rows, cols = max(body[0], 0), max(body[1], 0)
        cells = body[2:]
        grid = []
        idx = 0
        for _ in range(rows):
            row = []
            for _c in range(cols):
                row.append(cells[idx] if idx < len(cells) else 0)
                idx += 1
            grid.append(tuple(row))
        return tuple(grid)
    if dsl == "arithmetic" or kind == KIND_PAIR:
        a = body[0] if body else 0
        b = body[1] if len(body) > 1 else 0
        return (int(a), int(b))
    return [int(v) for v in body]


def encode_example_io(inputs: Any, outputs: Any, dsl: str | None = None) -> tuple[list[int], list[int]]:
    return encode_value(inputs, dsl), encode_value(outputs, dsl)


def clip_token(value: int) -> int:
    shifted = int(value) + VALUE_OFFSET
    if shifted < 0:
        return 0
    if shifted >= N_VALS:
        return N_VALS - 1
    return shifted


def thaw_like(value: Any) -> Any:
    return clone_value(value)


def frozen(value: Any) -> Any:
    return freeze_value(value)
