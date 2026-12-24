"""Family 4: two-dimensional grid / matrix transformations."""

from __future__ import annotations

import random
from typing import Any, Callable

from benchmark.dsl.base import DSL, PrimitiveError

MAX_SIDE = 8
CELL_CAP = 9


def _require_grid(name: str, value: Any) -> list[list[int]]:
    if not isinstance(value, (list, tuple)) or not value:
        raise PrimitiveError(f"{name} expects a non-empty grid, got {value!r}")
    grid: list[list[int]] = []
    width = None
    for r, row in enumerate(value):
        if not isinstance(row, (list, tuple)) or not row:
            raise PrimitiveError(f"{name} row {r} is invalid")
        if width is None:
            width = len(row)
        elif len(row) != width:
            raise PrimitiveError(f"{name} is not rectangular")
        out_row: list[int] = []
        for c, cell in enumerate(row):
            if isinstance(cell, bool) or not isinstance(cell, int):
                raise PrimitiveError(f"{name} cell ({r},{c}) is {cell!r}")
            out_row.append(int(cell))
        grid.append(out_row)
    if len(grid) > MAX_SIDE or (width or 0) > MAX_SIDE:
        raise PrimitiveError(f"{name} grid exceeds {MAX_SIDE}x{MAX_SIDE}")
    return grid


def _freeze_grid(grid: list[list[int]]) -> tuple[tuple[int, ...], ...]:
    return tuple(tuple(row) for row in grid)


def p_rot90(x: Any) -> list[list[int]]:
    g = _require_grid("rot90", x)
    rows, cols = len(g), len(g[0])
    return [[g[rows - 1 - r][c] for r in range(rows)] for c in range(cols)]


def p_rot180(x: Any) -> list[list[int]]:
    g = _require_grid("rot180", x)
    return [row[::-1] for row in g[::-1]]


def p_rot270(x: Any) -> list[list[int]]:
    g = _require_grid("rot270", x)
    rows, cols = len(g), len(g[0])
    return [[g[r][cols - 1 - c] for r in range(rows)] for c in range(cols)]


def p_flip_h(x: Any) -> list[list[int]]:
    g = _require_grid("flip_h", x)
    return [row[::-1] for row in g]


def p_flip_v(x: Any) -> list[list[int]]:
    g = _require_grid("flip_v", x)
    return g[::-1]


def p_transpose(x: Any) -> list[list[int]]:
    g = _require_grid("transpose", x)
    rows, cols = len(g), len(g[0])
    return [[g[r][c] for r in range(rows)] for c in range(cols)]


def p_invert_binary(x: Any) -> list[list[int]]:
    g = _require_grid("invert_binary", x)
    return [[0 if cell else 1 for cell in row] for row in g]


def p_invert_bounded(x: Any) -> list[list[int]]:
    g = _require_grid("invert_bounded", x)
    return [[CELL_CAP - max(0, min(CELL_CAP, cell)) for cell in row] for row in g]


def p_crop_border(x: Any) -> list[list[int]]:
    g = _require_grid("crop_border", x)
    if len(g) <= 2 or len(g[0]) <= 2:
        return g
    return [row[1:-1] for row in g[1:-1]]


def p_pad_border(x: Any) -> list[list[int]]:
    g = _require_grid("pad_border", x)
    if len(g) + 2 > MAX_SIDE or len(g[0]) + 2 > MAX_SIDE:
        return g
    width = len(g[0]) + 2
    top = [[0] * width]
    mid = [[0] + row + [0] for row in g]
    return top + mid + [[0] * width]


def p_shift_rows(x: Any) -> list[list[int]]:
    g = _require_grid("shift_rows", x)
    return g[1:] + g[:1]


def p_shift_cols(x: Any) -> list[list[int]]:
    g = _require_grid("shift_cols", x)
    return [row[1:] + row[:1] for row in g]


def p_sort_rows(x: Any) -> list[list[int]]:
    g = _require_grid("sort_rows", x)
    return [sorted(row) for row in g]


def p_mirror_h(x: Any) -> list[list[int]]:
    g = _require_grid("mirror_h", x)
    return [row + row[::-1] for row in g] if len(g[0]) * 2 <= MAX_SIDE else [row[::-1] for row in g]


def p_reverse_rows(x: Any) -> list[list[int]]:
    g = _require_grid("reverse_rows", x)
    return [row[::-1] for row in g]


def p_reverse_cols(x: Any) -> list[list[int]]:
    return p_flip_v(x)


def p_inc_mod(x: Any) -> list[list[int]]:
    g = _require_grid("inc_mod", x)
    return [[(cell + 1) % (CELL_CAP + 1) for cell in row] for row in g]


PRIMITIVES: dict[str, Callable[[Any], list[list[int]]]] = {
    "rot90": p_rot90,
    "rot180": p_rot180,
    "rot270": p_rot270,
    "flip_h": p_flip_h,
    "flip_v": p_flip_v,
    "transpose": p_transpose,
    "invert_binary": p_invert_binary,
    "invert_bounded": p_invert_bounded,
    "crop_border": p_crop_border,
    "pad_border": p_pad_border,
    "shift_rows": p_shift_rows,
    "shift_cols": p_shift_cols,
    "sort_rows": p_sort_rows,
    "mirror_h": p_mirror_h,
    "inc_mod": p_inc_mod,
    "reverse_cols": p_reverse_cols,
}

PRIMITIVE_DOCS = {
    "rot90": "Rotate the grid 90 degrees clockwise.",
    "rot180": "Rotate the grid 180 degrees.",
    "rot270": "Rotate the grid 270 degrees clockwise.",
    "flip_h": "Flip horizontally (reverse each row).",
    "flip_v": "Flip vertically (reverse row order).",
    "transpose": "Transpose rows and columns.",
    "invert_binary": "Map 0 to 1 and every nonzero cell to 0.",
    "invert_bounded": "Replace each cell v in 0..9 by 9-v after clamping.",
    "crop_border": "Remove a one-cell border when both sides are longer than 2.",
    "pad_border": "Pad a zero border when the result stays within 8x8.",
    "shift_rows": "Rotate rows downward by one.",
    "shift_cols": "Rotate columns right by one.",
    "sort_rows": "Sort each row independently.",
    "mirror_h": "Mirror horizontally when the doubled width stays within 8.",
    "inc_mod": "Increment every cell modulo 10.",
    "reverse_cols": "Reverse column order; equivalent to a vertical flip.",
}

IDIOMS = (
    ("rot90", "flip_h"),
    ("transpose", "invert_bounded"),
    ("shift_rows", "sort_rows"),
    ("pad_border", "crop_border"),
    ("flip_v", "rot180"),
    ("inc_mod", "invert_binary"),
    ("mirror_h", "flip_h"),
    ("shift_cols", "rot90"),
)


class GridsDSL(DSL):
    name = "grids"
    family = "grids"
    value_kind = "grid"
    value_cap = CELL_CAP
    composition_rules = (
        "Values are non-empty rectangular integer grids with side length at most 8 and "
        "cells typically in 0..9. Every primitive maps a grid to a grid. Size-changing ops "
        "are no-ops when the result would violate the 8x8 bound or collapse below 1x1. "
        "Depth is the number of primitive applications."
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
        return _freeze_grid(_require_grid("grids", value))

    def sample_input(
        self,
        rng: random.Random,
        length_range: tuple[int, int],
        value_range: int,
    ) -> Any:
        rows = rng.randint(*length_range)
        cols = rng.randint(*length_range)
        hi = max(1, min(CELL_CAP, value_range if value_range > 0 else 3))
        return [[rng.randint(0, hi) for _ in range(cols)] for _ in range(rows)]

    def is_acceptable_output(self, value: Any) -> bool:
        try:
            grid = _require_grid("grids", value)
        except PrimitiveError:
            return False
        return all(0 <= cell <= CELL_CAP or abs(cell) <= CELL_CAP for row in grid for cell in row)

    def probes(self) -> list[Any]:
        return [
            [[0, 1], [1, 0]],
            [[1, 2, 3], [4, 5, 6]],
            [[0, 0, 1], [1, 0, 1], [1, 1, 0]],
            [[2, 2], [3, 1], [0, 4]],
            [[9, 8, 7, 6], [5, 4, 3, 2]],
            [[1]],
            [[0, 1, 0], [1, 1, 1]],
            [[3, 1, 2], [0, 4, 4], [5, 5, 1]],
        ]

    def clone(self, value: Any) -> Any:
        return [list(row) for row in self.validate(value)]
