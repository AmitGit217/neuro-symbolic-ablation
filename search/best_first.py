"""A1: single best-first search with configurable partial credit or exact-match control."""

from __future__ import annotations

import heapq
import itertools
import time
from dataclasses import dataclass
from typing import Protocol, Sequence

from benchmark.types import Example, TaskPublicView
from benchmark.values import clone_value, values_equal
from evaluation.leakage import LeakageGuard
from library.library import Library
from search.deduplication import Deduper
from search.scoring import (
    DEFAULT_WEIGHTS,
    PartialCreditWeights,
    exact_match_score,
    partial_score,
)
from search.search_trace import SearchTrace


class ExpansionGuide(Protocol):
    def score_expansion(
        self,
        support_examples: Sequence[Example],
        partial_program: Sequence[str],
        candidate_primitive: str,
    ) -> float: ...


@dataclass(frozen=True)
class GuidanceWeights:
    """Combination weights for A5. Frozen after development-seed tuning."""

    partial_credit: float = 1.0
    complexity: float = 0.2
    guidance: float = 0.25

    def validate(self) -> None:
        if min(self.partial_credit, self.complexity, self.guidance) < 0:
            raise ValueError("guidance combination weights must be non-negative")


def search_best_first(
    library: Library,
    view: TaskPublicView,
    budget: int,
    max_program_length: int,
    objective: str = "partial_credit",
    weights: PartialCreditWeights = DEFAULT_WEIGHTS,
    depth_penalty: float = 0.2,
    arm: str = "A1",
    guard: LeakageGuard | None = None,
    deduper: Deduper | None = None,
    guidance: ExpansionGuide | None = None,
    guidance_weights: GuidanceWeights | None = None,
) -> tuple[tuple[int, ...] | None, SearchTrace]:
    """Best-first search. Exactly one implementation exists in the v2.0 codebase.

    Default priority = score(candidate) - depth_penalty * length.
    With neural guidance, priority =
        pc_weight * score + guide_weight * guide - complexity_weight * length.
    Ties break by shorter length, then lexicographic expanded program, then insertion order.
    Search sees support examples only. Guidance never receives task ids or final eval outputs.
    """
    if objective not in {"partial_credit", "exact_match"}:
        raise ValueError(f"unknown objective {objective}")
    weights.validate()
    if guidance is not None:
        if guidance_weights is None:
            guidance_weights = GuidanceWeights(complexity=depth_penalty)
        guidance_weights.validate()
    if guard is not None:
        guard.assert_no_final_eval_fields(view, context="search_best_first.view")
        guard.assert_examples_allowed(view.support, context="search_best_first.support")
        # Validation examples are not used for search priorities.
        guard.assert_examples_allowed(
            view.validation, context="search_best_first.validation_present_but_unused"
        )

    t0 = time.perf_counter()
    targets = [clone_value(ex.outputs) for ex in view.support]
    support_inputs = [clone_value(ex.inputs) for ex in view.support]
    n_symbols = len(library.names)
    trace = SearchTrace(task_id=view.task_id, arm=arm, seed=view.seed)
    ops0 = library.stats.primitive_ops
    counter = itertools.count()
    heap: list[tuple] = []
    found: tuple[int, ...] | None = None
    unique = 0

    def score_outputs(outs: Sequence[Sequence[int]]) -> float:
        if objective == "exact_match":
            return exact_match_score(outs, targets)
        return partial_score(outs, targets, weights, dsl=getattr(view, "dsl", "lists"))

    def consider(prefix: tuple[int, ...], parent_outs: list) -> tuple[int, ...] | None:
        nonlocal found, unique
        for symbol in range(n_symbols):
            if trace.candidate_evaluations >= budget:
                return None
            child = prefix + (symbol,)
            if deduper is not None and not deduper.accept(child):
                trace.log(
                    {
                        "event": "duplicate",
                        "program": list(library.expand(child)),
                    }
                )
                continue
            child_outs = [library.run_symbol(symbol, clone_value(o)) for o in parent_outs]
            trace.candidate_evaluations += 1
            unique += 1
            exact = all(values_equal(a, b) for a, b in zip(child_outs, targets))
            child_score = score_outputs(child_outs)
            guide_score = 0.0
            if guidance is not None:
                guide_score = float(
                    guidance.score_expansion(
                        view.support,
                        tuple(library.names[s] for s in prefix),
                        library.names[symbol],
                    )
                )
                trace.neural_evals += 1
            trace.log(
                {
                    "event": "evaluate",
                    "program": [library.names[s] for s in child],
                    "expanded": list(library.expand(child)),
                    "score": child_score,
                    "guide_score": guide_score,
                    "exact": exact,
                }
            )
            if exact:
                return child
            if len(child) < max_program_length:
                if guidance is None or guidance_weights is None:
                    priority = child_score - depth_penalty * len(child)
                else:
                    priority = (
                        guidance_weights.partial_credit * child_score
                        + guidance_weights.guidance * guide_score
                        - guidance_weights.complexity * len(child)
                    )
                expanded = library.expand(child)
                heapq.heappush(
                    heap,
                    (
                        -priority,
                        len(child),
                        expanded,
                        next(counter),
                        child,
                        child_outs,
                    ),
                )
        return None

    hit = consider((), [clone_value(x) for x in support_inputs])
    if hit is not None:
        found = hit
    while found is None and heap and trace.candidate_evaluations < budget:
        _, _, _, _, prog, outs = heapq.heappop(heap)
        hit = consider(prog, outs)
        if hit is not None:
            found = hit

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
