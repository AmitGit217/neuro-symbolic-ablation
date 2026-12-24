"""Cross-DSL anti-leakage checks, including deliberate leak detection."""

from __future__ import annotations

import pytest

from benchmark.dsl import FAMILY_NAMES
from benchmark.generators.family import FamilyGenerationConfig, generate_family_split
from evaluation.leakage import LeakageError, LeakageGuard
from library.library import Library
from search.bfs import search_bfs


def _tiny(dsl: str, seed: int, split: str = "evaluation"):
    return generate_family_split(
        split,
        seed,
        FamilyGenerationConfig(
            dsl=dsl,
            n_tasks=8,
            counts_by_depth=tuple((d, 1) for d in range(1, 9)),
        ),
    )


def test_deliberate_leak_detected_for_every_dsl():
    for dsl in FAMILY_NAMES:
        tasks = _tiny(dsl, 0)
        guard = LeakageGuard()
        guard.register_final_eval(tasks)
        leaked = list(tasks[0].id_test)
        assert guard.inject_and_detect(leaked, context=f"{dsl}.deliberate")
        with pytest.raises(LeakageError):
            guard.assert_examples_allowed(leaked, context=f"{dsl}.search")
        ood = list(tasks[0].ood_test)
        with pytest.raises(LeakageError):
            guard.assert_examples_allowed(ood, context=f"{dsl}.ood")


def test_search_on_each_dsl_does_not_touch_final_eval():
    for dsl in FAMILY_NAMES:
        tasks = _tiny(dsl, 1)
        guard = LeakageGuard()
        guard.register_final_eval(tasks)
        library = Library(dsl_name=dsl)
        search_bfs(
            library,
            tasks[0].public_view(),
            budget=24,
            max_program_length=2,
            guard=guard,
        )
        assert guard.events == []


def test_cross_dsl_inputs_are_not_confused_by_guard():
    lists = _tiny("lists", 2)
    fsm = _tiny("fsm", 2)
    guard = LeakageGuard()
    guard.register_final_eval(lists)
    # FSM support examples must not be treated as list-task final eval unless identical.
    guard.assert_examples_allowed(fsm[0].support, context="cross_dsl.support")
