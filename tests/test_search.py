"""Search determinism, single best-first implementation, dedup, traces, adversarial scores."""

from __future__ import annotations

import ast
from pathlib import Path

from library.library import Library
from search.best_first import search_best_first
from search.bfs import search_bfs
from search.deduplication import Deduper
from search.scoring import (
    PartialCreditWeights,
    adversarial_misleading_pair,
    exact_match_score,
    list_similarity,
    partial_score,
)
from search.search_trace import TRACE_FIELDS, validate_trace


ROOT = Path(__file__).resolve().parents[1]


def test_single_search_best_first_definition():
    tree = ast.parse((ROOT / "search" / "best_first.py").read_text(encoding="utf-8"))
    defs = [
        node.name
        for node in ast.walk(tree)
        if isinstance(node, ast.FunctionDef) and node.name == "search_best_first"
    ]
    assert defs == ["search_best_first"]
    v2_defs = []
    for path in ROOT.rglob("*.py"):
        if "v1" in path.parts or "tests" in path.parts:
            continue
        source = path.read_text(encoding="utf-8")
        parsed = ast.parse(source)
        for node in ast.walk(parsed):
            if isinstance(node, ast.FunctionDef) and node.name == "search_best_first":
                v2_defs.append(str(path.relative_to(ROOT)))
    assert v2_defs == ["search/best_first.py"]


def test_v1_still_contains_historical_duplicate():
    source = (ROOT / "v1" / "experiment.py").read_text(encoding="utf-8")
    assert source.count("def search_best_first(") == 2


def test_bfs_is_deterministic(dev_tasks, library, guard):
    view = dev_tasks[0].public_view()
    p1, t1 = search_bfs(library, view, budget=80, max_program_length=3, guard=guard)
    p2, t2 = search_bfs(Library(), view, budget=80, max_program_length=3, guard=guard)
    assert p1 == p2
    assert t1.candidate_evaluations == t2.candidate_evaluations
    assert [e["program"] for e in t1.events if e["event"] == "evaluate"] == [
        e["program"] for e in t2.events if e["event"] == "evaluate"
    ]


def test_best_first_is_deterministic(dev_tasks, guard):
    view = next(t for t in dev_tasks if t.depth == 1).public_view()
    kwargs = dict(
        budget=120,
        max_program_length=3,
        objective="partial_credit",
        weights=PartialCreditWeights(),
        depth_penalty=0.2,
        guard=guard,
    )
    p1, t1 = search_best_first(Library(), view, **kwargs)
    p2, t2 = search_best_first(Library(), view, **kwargs)
    assert p1 == p2
    assert t1.candidate_evaluations == t2.candidate_evaluations
    evals1 = [e for e in t1.events if e["event"] == "evaluate"]
    evals2 = [e for e in t2.events if e["event"] == "evaluate"]
    assert evals1 == evals2


def test_bfs_finds_depth1_identity_like_task(dev_tasks, guard):
    task = next(t for t in dev_tasks if t.canon == ("add1",) or t.depth == 1)
    program, trace = search_bfs(
        Library(), task.public_view(), budget=32, max_program_length=2, guard=guard
    )
    assert program is not None
    assert trace.support_exact is True
    validate_trace(trace.to_dict())
    for field in TRACE_FIELDS:
        assert field in trace.to_dict()


def test_trace_schema_complete(dev_tasks, guard):
    task = dev_tasks[0]
    _, trace = search_best_first(
        Library(),
        task.public_view(),
        budget=40,
        max_program_length=2,
        guard=guard,
    )
    payload = trace.to_dict()
    validate_trace(payload)
    assert payload["arm"] == "A1"
    assert payload["seed"] == task.seed


def test_adversarial_misleading_partial_credit():
    target, near_miss, distant = adversarial_misleading_pair()
    near = list_similarity(near_miss, target)
    far = list_similarity(distant, target)
    exact = list_similarity(target, target)
    assert exact == 1.0
    assert near > 0.8
    assert near > far
    assert near < 1.0
    assert exact_match_score([near_miss], [target]) == 0.0
    assert partial_score([near_miss], [target]) == near


def test_exact_match_control_does_not_treat_near_miss_as_solved():
    target, near_miss, _ = adversarial_misleading_pair()
    assert exact_match_score([near_miss], [target]) == 0.0
    weights = PartialCreditWeights(length=0.25, positional=0.40, jaccard=0.35)
    weights.validate()


def test_partial_credit_weights_are_configurable():
    target, near_miss, _ = adversarial_misleading_pair()
    default = list_similarity(near_miss, target, PartialCreditWeights())
    length_only = list_similarity(
        near_miss, target, PartialCreditWeights(length=1.0, positional=0.0, jaccard=0.0)
    )
    assert default != length_only
    assert length_only == 1.0  # same length, still inexact as a program


def test_syntactic_dedup_with_macro(library):
    library.add_macro(("add1", "sub1"), contributing_tasks=["t0", "t1"], task_count=2)
    macro_idx = library.names.index("M[add1>sub1]")
    add1 = library.names.index("add1")
    sub1 = library.names.index("sub1")
    deduper = Deduper(library=library, syntactic=True, behavioral=False)
    assert deduper.accept((macro_idx,))
    assert not deduper.accept((add1, sub1))
    assert deduper.duplicates_removed == 1
    assert deduper.unique_states == 1


def test_behavioral_dedup_counts_compute_and_keeps_first(library):
    add1 = library.names.index("add1")
    sub1 = library.names.index("sub1")
    deduper = Deduper(library=library, syntactic=True, behavioral=True)
    # add1 then sub1 vs sub1 then add1 are syntactically different and usually
    # behaviorally equal on integer lists.
    assert deduper.accept((add1, sub1))
    accepted_second = deduper.accept((sub1, add1))
    assert accepted_second is False
    assert deduper.duplicates_removed >= 1
    assert deduper.dedup_compute > 0
    # A diverse representative with different behavior is kept.
    mul2 = library.names.index("mul2")
    assert deduper.accept((mul2,))
    assert deduper.unique_states == 2


def test_search_dedup_records_duplicates(dev_tasks, guard):
    library = Library()
    library.add_macro(("add1", "mul2"), contributing_tasks=["a", "b"], task_count=2)
    view = dev_tasks[0].public_view()
    deduper = Deduper(library=library, syntactic=True, behavioral=False)
    _, trace = search_bfs(
        library,
        view,
        budget=60,
        max_program_length=2,
        guard=guard,
        deduper=deduper,
    )
    assert trace.duplicates_removed == deduper.duplicates_removed
    assert trace.unique_states == deduper.unique_states
