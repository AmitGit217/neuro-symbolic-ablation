"""Anti-leakage checks, including a deliberate injected leak."""

from __future__ import annotations

import inspect

import pytest

from evaluation.leakage import LeakageError, LeakageGuard
from evaluation.runner import run_symbolic_arm
from library.library import Library
from library.macro_extraction import compress_library
from library.macro_validation import CandidateProgram
from neural.transducer import SupportConditionedTransducer
from search.best_first import search_best_first
from search.bfs import search_bfs
from search.scoring import partial_score


def test_search_rejects_full_task(dev_tasks, guard):
    with pytest.raises(LeakageError):
        guard.assert_no_final_eval_fields(dev_tasks[0], context="test")


def test_search_support_is_clean(dev_tasks, guard, library):
    view = dev_tasks[0].public_view()
    search_bfs(library, view, budget=20, max_program_length=2, guard=guard)
    search_best_first(Library(), view, budget=20, max_program_length=2, guard=guard)


def test_deliberate_leak_is_detected(eval_tasks, guard):
    leaked = list(eval_tasks[0].id_test)
    assert guard.inject_and_detect(leaked, context="deliberate_injection")
    with pytest.raises(LeakageError):
        guard.assert_examples_allowed(leaked, context="search_scoring")
    with pytest.raises(LeakageError):
        partial_score(
            [list(ex.outputs) for ex in leaked],
            [list(ex.outputs) for ex in leaked],
        )
        # The scorer itself is numeric; the guard is the enforcement point.
        guard.assert_examples_allowed(leaked, context="search_scoring_after_partial")


def test_ood_leak_is_detected(eval_tasks, guard):
    leaked = list(eval_tasks[0].ood_test)
    with pytest.raises(LeakageError):
        guard.assert_examples_allowed(leaked, context="macro_extraction")


def test_macro_extraction_uses_public_views_only(dev_tasks, guard, library):
    views = {t.task_id: t.public_view() for t in dev_tasks}
    candidates = []
    for task in dev_tasks:
        # Use the canonical program if it is expressible in the base library.
        program = tuple(library.names.index(name) for name in task.canon)
        candidates.append(
            CandidateProgram(
                task_id=task.task_id,
                program=program,
                expanded=library.expand(program),
            )
        )
    compress_library(
        library,
        candidates,
        views,
        require_validation=True,
        min_task_count=1,
        guard=guard,
    )


def test_macro_extraction_rejects_final_eval_examples(eval_tasks, guard, library):
    task = eval_tasks[0]
    with pytest.raises(LeakageError):
        guard.assert_examples_allowed(task.id_test, context="macro_extraction.injected")


def test_transducer_cannot_access_task_ids():
    params = inspect.signature(SupportConditionedTransducer.predict).parameters
    assert "task_id" not in params
    assert "tid" not in params
    assert "support" in params
    assert "queries" in params
    model = SupportConditionedTransducer(d_model=16, hidden=32)
    report = model.architecture_report()
    assert report["uses_task_id"] is False
    assert "task_id" not in report["inference_inputs"]
    source = inspect.getsource(SupportConditionedTransducer)
    assert "nn.Embedding(n_tasks" not in source
    assert "self.temb" not in source


def test_runner_never_passes_final_eval_into_search(dev_tasks, guard):
    records, _ = run_symbolic_arm(
        "A1",
        dev_tasks,
        budget=40,
        max_program_length=2,
        guard=guard,
    )
    assert records
    # Scoring after search may read ID/OOD; the guard event log must stay empty
    # because those reads happen in the evaluator, not through the guard.
    assert guard.events == []
