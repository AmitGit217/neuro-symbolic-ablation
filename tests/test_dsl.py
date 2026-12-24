"""Unit tests for every primitive and interpreter semantics."""

from __future__ import annotations

import pytest

from benchmark.dsl import BASE_NAMES, PRIMITIVE_DOCS, PRIMITIVES, PrimitiveError, apply_primitive
from benchmark.interpreter import Interpreter, run_base


CASES = {
    "add1": ([0, -1, 4], [1, 0, 5]),
    "sub1": ([0, -1, 4], [-1, -2, 3]),
    "mul2": ([0, -3, 4], [0, -6, 8]),
    "neg": ([0, -3, 4], [0, 3, -4]),
    "abs": ([0, -3, 4], [0, 3, 4]),
    "sq": ([0, -3, 4], [0, 9, 16]),
    "reverse": ([1, 2, 3], [3, 2, 1]),
    "sort_asc": ([3, -1, 2], [-1, 2, 3]),
    "sort_desc": ([3, -1, 2], [3, 2, -1]),
    "drop_first": ([9, 8, 7], [8, 7]),
    "drop_last": ([9, 8, 7], [9, 8]),
    "filter_pos": ([-1, 0, 2, 3], [2, 3]),
    "filter_even": ([-2, -1, 0, 3, 4], [-2, 0, 4]),
    "cumsum": ([1, 2, 3], [1, 3, 6]),
    "diff": ([1, 4, 2], [3, -2]),
    "dedup": ([1, 1, 2, 2, 2, 1], [1, 2, 1]),
}


def test_every_primitive_is_documented_and_callable():
    assert set(BASE_NAMES) == set(PRIMITIVES) == set(CASES) == set(PRIMITIVE_DOCS)
    for name in BASE_NAMES:
        assert callable(PRIMITIVES[name])
        assert PRIMITIVE_DOCS[name]


@pytest.mark.parametrize("name", list(CASES))
def test_primitive_semantics(name):
    inp, expected = CASES[name]
    assert apply_primitive(name, inp) == expected


@pytest.mark.parametrize("name", list(CASES))
def test_primitive_empty_list(name):
    out = apply_primitive(name, [])
    assert isinstance(out, list)
    if name in {"drop_first", "drop_last", "diff"}:
        assert out == []
    else:
        assert out == []


def test_unknown_primitive_rejected():
    with pytest.raises(PrimitiveError):
        apply_primitive("not_a_prim", [1, 2])


def test_non_int_input_rejected():
    with pytest.raises(PrimitiveError):
        apply_primitive("add1", [1, 2.5])  # type: ignore[list-item]


def test_interpreter_composes_in_order_and_counts_ops():
    interp = Interpreter()
    out = interp.execute(["add1", "mul2"], [1, 2, 3])
    assert out == [4, 6, 8]
    assert interp.stats.primitive_ops == 2
    assert interp.stats.programs_executed == 1


def test_run_base_matches_interpreter():
    program = ["filter_pos", "sort_asc", "reverse"]
    xs = [-2, 3, 1, 0, 4]
    assert run_base(program, xs) == Interpreter().execute(program, xs)


def test_drop_on_singleton_and_empty():
    assert apply_primitive("drop_first", [7]) == []
    assert apply_primitive("drop_last", [7]) == []
    assert apply_primitive("diff", [7]) == []
    assert apply_primitive("diff", []) == []
