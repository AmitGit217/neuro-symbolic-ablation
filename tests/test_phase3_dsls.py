"""Unit tests for every primitive in all five DSL families."""

from __future__ import annotations

import pytest

from benchmark.dsl import FAMILY_NAMES, PrimitiveError, all_dsls, get_dsl
from benchmark.dsl.arithmetic import PRIMITIVES as ARITH_PRIMS
from benchmark.dsl.fsm import PRIMITIVES as FSM_PRIMS
from benchmark.dsl.grids import PRIMITIVES as GRID_PRIMS
from benchmark.dsl.strings import PRIMITIVES as STR_PRIMS
from benchmark.interpreter import Interpreter


LIST_CASES = {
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

ARITH_CASES = {
    "add1": ((3, 4), (4, 4)),
    "sub1": ((3, 4), (2, 4)),
    "mul2": ((3, 4), (6, 4)),
    "neg": ((3, -4), (-3, 4)),
    "abs": ((-3, -4), (3, 4)),
    "sq": ((-3, 4), (9, 4)),
    "swap": ((3, 4), (4, 3)),
    "add_pair": ((3, 4), (7, 4)),
    "sub_pair": ((3, 4), (-1, 4)),
    "mul_pair": ((3, 4), (12, 4)),
    "mod": ((7, 3), (1, 3)),
    "bit_and": ((6, 3), (2, 3)),
    "bit_or": ((6, 3), (7, 3)),
    "bit_xor": ((6, 3), (5, 3)),
    "clamp": ((100, -100), (64, -64)),
    "max_pair": ((3, 4), (4, 4)),
    "min_pair": ((3, 4), (3, 4)),
    "piecewise": ((-2, 5), (5, 5)),
}

STRING_CASES = {
    "reverse": ("abc", "cba"),
    "upper": ("Ab", "AB"),
    "lower": ("Ab", "ab"),
    "strip": ("  xy  ", "xy"),
    "drop_first": ("abc", "bc"),
    "drop_last": ("abc", "ab"),
    "duplicate": ("ab", "abab"),
    "rotate_left": ("abc", "bca"),
    "rotate_right": ("abc", "cab"),
    "filter_vowels": ("a1b2e", "ae"),
    "filter_digits": ("a1b2e", "12"),
    "filter_alpha": ("a1b2e", "abe"),
    "prefix_x": ("ab", "xab"),
    "suffix_z": ("ab", "abz"),
    "dedup_adjacent": ("aaabbc", "abc"),
    "replace_ae": ("banana", "benene"),
    "swapcase": ("AbC", "aBc"),
    "take_half": ("abcd", "ab"),
}

GRID_CASES = {
    "rot90": ([[1, 2], [3, 4]], [[3, 1], [4, 2]]),
    "rot180": ([[1, 2], [3, 4]], [[4, 3], [2, 1]]),
    "rot270": ([[1, 2], [3, 4]], [[2, 4], [1, 3]]),
    "flip_h": ([[1, 2], [3, 4]], [[2, 1], [4, 3]]),
    "flip_v": ([[1, 2], [3, 4]], [[3, 4], [1, 2]]),
    "transpose": ([[1, 2, 3], [4, 5, 6]], [[1, 4], [2, 5], [3, 6]]),
    "invert_binary": ([[0, 1], [2, 0]], [[1, 0], [0, 1]]),
    "invert_bounded": ([[0, 9], [3, 1]], [[9, 0], [6, 8]]),
    "crop_border": (
        [[1, 2, 3], [4, 5, 6], [7, 8, 9]],
        [[5]],
    ),
    "pad_border": ([[1]], [[0, 0, 0], [0, 1, 0], [0, 0, 0]]),
    "shift_rows": ([[1, 2], [3, 4]], [[3, 4], [1, 2]]),
    "shift_cols": ([[1, 2], [3, 4]], [[2, 1], [4, 3]]),
    "sort_rows": ([[3, 1], [4, 2]], [[1, 3], [2, 4]]),
    "mirror_h": ([[1, 2]], [[1, 2, 2, 1]]),
    "inc_mod": ([[9, 0]], [[0, 1]]),
    "reverse_cols": ([[1, 2], [3, 4]], [[3, 4], [1, 2]]),
}

FSM_CASES = {
    "running_parity": ([1, 0, 1, 1], [1, 1, 0, 1]),
    "toggle_on_zero": ([1, 0, 2, 0], [0, 1, 1, 0]),
    "latch_max": ([1, 3, 2, 0], [1, 3, 3, 3]),
    "latch_min": ([3, 1, 2, 4], [3, 1, 1, 1]),
    "run_length": ([1, 1, 2], [1, 2, 2, 1]),
    "running_sum_mod": ([2, 4, 1], [2, 1, 2]),
    "threshold_trigger": ([1, 3, 0], [0, 1, 1]),
    "window_sum3": ([1, 2, 3], [1, 3, 6]),
    "diff": ([1, 4, 2], [1, 3, -2]),
    "abs": ([-1, 2, -3], [1, 2, 3]),
    "cummax_reset": ([1, 3, -1, 2], [1, 3, 0, 2]),
    "count_nonzero": ([0, 1, 0, 2], [0, 1, 1, 2]),
    "hold_repeat": ([1, 1, 2], [1, 1, 2]),
    "rising_edge": ([1, 3, 2, 4], [0, 1, 0, 1]),
    "mod3": ([1, 2, 3, 4], [1, 2, 0, 1]),
    "clip_symbol": ([-9, 0, 9], [-7, 0, 7]),
}


def test_five_families_registered():
    assert FAMILY_NAMES == ("lists", "arithmetic", "strings", "grids", "fsm")
    assert len(all_dsls()) == 5
    for dsl in all_dsls():
        assert dsl.primitive_names
        assert set(dsl.primitive_names) == set(dsl.primitive_docs)
        assert dsl.composition_rules
        report = dsl.describe()
        assert report["n_primitives"] == len(dsl.primitive_names)


@pytest.mark.parametrize("name", list(LIST_CASES))
def test_lists_primitive(name):
    inp, expected = LIST_CASES[name]
    assert get_dsl("lists").apply(name, inp) == expected


@pytest.mark.parametrize("name", list(ARITH_CASES))
def test_arithmetic_primitive(name):
    inp, expected = ARITH_CASES[name]
    assert get_dsl("arithmetic").apply(name, inp) == expected


@pytest.mark.parametrize("name", list(STRING_CASES))
def test_strings_primitive(name):
    inp, expected = STRING_CASES[name]
    assert get_dsl("strings").apply(name, inp) == expected


@pytest.mark.parametrize("name", list(GRID_CASES))
def test_grids_primitive(name):
    inp, expected = GRID_CASES[name]
    got = get_dsl("grids").apply(name, inp)
    assert [list(row) for row in got] == expected


@pytest.mark.parametrize("name", list(FSM_CASES))
def test_fsm_primitive(name):
    inp, expected = FSM_CASES[name]
    assert get_dsl("fsm").apply(name, inp) == expected


def test_every_family_primitive_has_a_unit_case():
    assert set(LIST_CASES) == set(get_dsl("lists").primitive_names)
    assert set(ARITH_CASES) == set(ARITH_PRIMS) == set(get_dsl("arithmetic").primitive_names)
    assert set(STRING_CASES) == set(STR_PRIMS) == set(get_dsl("strings").primitive_names)
    assert set(GRID_CASES) == set(GRID_PRIMS) == set(get_dsl("grids").primitive_names)
    assert set(FSM_CASES) == set(FSM_PRIMS) == set(get_dsl("fsm").primitive_names)


@pytest.mark.parametrize("family", FAMILY_NAMES)
def test_interpreter_counts_ops_and_rejects_unknown(family):
    dsl = get_dsl(family)
    interp = Interpreter(dsl_name=family)
    probe = dsl.probes()[0]
    name = dsl.primitive_names[0]
    out = interp.execute([name], probe)
    assert interp.stats.primitive_ops == 1
    dsl.validate(out)
    with pytest.raises(PrimitiveError):
        dsl.apply("not_a_prim", probe)


@pytest.mark.parametrize("family", FAMILY_NAMES)
def test_invalid_inputs_rejected(family):
    dsl = get_dsl(family)
    with pytest.raises(PrimitiveError):
        dsl.validate(object())
