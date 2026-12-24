"""Mine macros from verified programs. Cross-task counts ignore within-task repeats."""

from __future__ import annotations

from collections import defaultdict
from typing import Sequence

from evaluation.leakage import LeakageGuard
from library.library import Library
from library.macro_validation import CandidateProgram, validate_candidate
from library.versioning import LibraryVersion, snapshot
from benchmark.types import TaskPublicView


def compress_library(
    library: Library,
    candidates: Sequence[CandidateProgram],
    views: dict[str, TaskPublicView],
    require_validation: bool = True,
    top_k: int = 3,
    max_macros: int = 9,
    min_task_count: int = 2,
    max_expansion: int = 4,
    guard: LeakageGuard | None = None,
) -> tuple[list[str], LibraryVersion]:
    if guard is not None:
        for view in views.values():
            guard.assert_no_final_eval_fields(view, context="macro_extraction.view")
            guard.assert_examples_allowed(view.support, context="macro_extraction.support")
            guard.assert_examples_allowed(
                view.validation, context="macro_extraction.validation"
            )

    accepted: list[CandidateProgram] = []
    for candidate in candidates:
        view = views[candidate.task_id]
        result = validate_candidate(
            library, candidate, view, require_validation=require_validation, guard=guard
        )
        if result.accepted:
            accepted.append(candidate)

    # pair -> set of task ids (within-task repeats count once)
    tasks_for_pair: dict[tuple[int, int], set[str]] = defaultdict(set)
    first_seen: dict[tuple[int, int], int] = {}
    order = 0
    for candidate in accepted:
        seen_in_task: set[tuple[int, int]] = set()
        prog = candidate.program
        for i in range(len(prog) - 1):
            pair = (prog[i], prog[i + 1])
            if pair in seen_in_task:
                continue
            seen_in_task.add(pair)
            tasks_for_pair[pair].add(candidate.task_id)
            if pair not in first_seen:
                first_seen[pair] = order
                order += 1

    ranked = sorted(
        tasks_for_pair,
        key=lambda pair: (-len(tasks_for_pair[pair]), first_seen[pair]),
    )
    added: list[str] = []
    existing = set(library.expansions)
    for pair in ranked:
        if len(library.macros) >= max_macros or len(added) >= top_k:
            break
        task_count = len(tasks_for_pair[pair])
        if task_count < min_task_count:
            break
        expansion = library.expansions[pair[0]] + library.expansions[pair[1]]
        if expansion in existing or len(expansion) > max_expansion:
            continue
        name = library.add_macro(
            expansion,
            contributing_tasks=sorted(tasks_for_pair[pair]),
            task_count=task_count,
        )
        if name:
            existing.add(expansion)
            added.append(name)
    return added, snapshot(library, added)
