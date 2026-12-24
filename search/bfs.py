"""A0: uninformed breadth-first search with exact-match objective."""

from __future__ import annotations

import time
from typing import Any, Sequence

from benchmark.types import Example, TaskPublicView
from benchmark.values import clone_value, values_equal
from evaluation.leakage import LeakageGuard
from library.library import Library
from search.deduplication import Deduper
from search.search_trace import SearchTrace


def _support_io(support: Sequence[Example]) -> tuple[list[Any], list[Any]]:
    inputs = [clone_value(ex.inputs) for ex in support]
    targets = [clone_value(ex.outputs) for ex in support]
    return inputs, targets


def search_bfs(
    library: Library,
    view: TaskPublicView,
    budget: int,
    max_program_length: int,
    arm: str = "A0",
    guard: LeakageGuard | None = None,
    deduper: Deduper | None = None,
) -> tuple[tuple[int, ...] | None, SearchTrace]:
    if guard is not None:
        guard.assert_no_final_eval_fields(view, context="search_bfs.view")
        guard.assert_examples_allowed(view.support, context="search_bfs.support")
    t0 = time.perf_counter()
    inputs, targets = _support_io(view.support)
    n_symbols = len(library.names)
    trace = SearchTrace(task_id=view.task_id, arm=arm, seed=view.seed)
    ops0 = library.stats.primitive_ops
    frontier: list[tuple[tuple[int, ...], list[Any]]] = [
        ((), [clone_value(x) for x in inputs])
    ]
    found: tuple[int, ...] | None = None
    unique = 1
    for _depth in range(1, max_program_length + 1):
        next_frontier: list[tuple[tuple[int, ...], list[Any]]] = []
        for prog, outs in frontier:
            for symbol in range(n_symbols):
                if trace.candidate_evaluations >= budget:
                    trace.elapsed_ms = (time.perf_counter() - t0) * 1000.0
                    trace.unique_states = unique if deduper is None else deduper.unique_states
                    trace.duplicates_removed = 0 if deduper is None else deduper.duplicates_removed
                    trace.primitive_ops = library.stats.primitive_ops - ops0
                    trace.dedup_compute = 0 if deduper is None else deduper.dedup_compute
                    return None, trace
                child = prog + (symbol,)
                if deduper is not None and not deduper.accept(child):
                    trace.log(
                        {
                            "event": "duplicate",
                            "program": list(library.expand(child)),
                        }
                    )
                    continue
                child_outs = [library.run_symbol(symbol, clone_value(o)) for o in outs]
                trace.candidate_evaluations += 1
                unique += 1
                exact = all(values_equal(a, b) for a, b in zip(child_outs, targets))
                trace.log(
                    {
                        "event": "evaluate",
                        "program": [library.names[s] for s in child],
                        "expanded": list(library.expand(child)),
                        "exact": exact,
                    }
                )
                if exact:
                    found = child
                    break
                next_frontier.append((child, child_outs))
            if found is not None:
                break
        if found is not None:
            break
        frontier = next_frontier
    trace.elapsed_ms = (time.perf_counter() - t0) * 1000.0
    trace.unique_states = unique if deduper is None else deduper.unique_states
    trace.duplicates_removed = 0 if deduper is None else deduper.duplicates_removed
    trace.primitive_ops = library.stats.primitive_ops - ops0
    trace.dedup_compute = 0 if deduper is None else deduper.dedup_compute
    if found is not None:
        trace.selected_program = [library.names[s] for s in found]
        trace.expanded_program = list(library.expand(found))
        trace.support_exact = True
    return found, trace
