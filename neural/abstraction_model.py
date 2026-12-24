"""A7 learned abstraction discovery via frequent subprogram mining.

Abstractions are variable-length reusable fragments. They are independent of
A2's fixed two-operation macros. Every accepted abstraction has a traceable
definition, independent validation, and a recorded discovery compute cost.
"""

from __future__ import annotations

import time
from collections import defaultdict
from dataclasses import asdict, dataclass, field
from typing import Sequence

from benchmark.dsl import get_dsl
from benchmark.interpreter import run_base
from benchmark.types import TaskPublicView
from benchmark.values import flatten_numbers
from evaluation.leakage import LeakageGuard
from library.library import Library
from library.macro_validation import CandidateProgram, validate_candidate
from search.deduplication import default_probes


@dataclass(frozen=True)
class AbstractionDefinition:
    name: str
    expansion: tuple[str, ...]
    contributing_tasks: tuple[str, ...]
    task_count: int
    length: int
    independently_validated: bool
    validation_reason: str
    discovery_compute: dict[str, float | int]

    def to_dict(self) -> dict:
        payload = asdict(self)
        payload["expansion"] = list(self.expansion)
        payload["contributing_tasks"] = list(self.contributing_tasks)
        return payload


@dataclass
class AbstractionDiscoveryReport:
    added: list[AbstractionDefinition]
    rejected: list[dict]
    compute: dict[str, float | int]
    n_verified_programs: int

    def to_dict(self) -> dict:
        return {
            "added": [item.to_dict() for item in self.added],
            "rejected": self.rejected,
            "compute": self.compute,
            "n_verified_programs": self.n_verified_programs,
        }


def _subsequences(program: Sequence[str], min_len: int, max_len: int) -> list[tuple[str, ...]]:
    found: list[tuple[str, ...]] = []
    n = len(program)
    for length in range(min_len, min(max_len, n) + 1):
        seen: set[tuple[str, ...]] = set()
        for i in range(0, n - length + 1):
            frag = tuple(program[i : i + length])
            if frag in seen:
                continue
            seen.add(frag)
            found.append(frag)
    return found


def _probe_defined(expansion: Sequence[str], value_cap: int = 400, dsl_name: str = "lists") -> bool:
    dsl = get_dsl(dsl_name)
    for probe in default_probes(dsl_name):
        try:
            out = run_base(expansion, probe, dsl_name=dsl_name)
        except Exception:
            return False
        nums = flatten_numbers(out)
        if any(abs(v) > max(value_cap, dsl.value_cap) * 4 for v in nums):
            return False
    return True


def discover_abstractions(
    library: Library,
    candidates: Sequence[CandidateProgram],
    views: dict[str, TaskPublicView],
    require_validation: bool = True,
    min_len: int = 2,
    max_len: int = 5,
    min_task_count: int = 2,
    max_abstractions: int = 9,
    top_k: int = 4,
    guard: LeakageGuard | None = None,
) -> AbstractionDiscoveryReport:
    t0 = time.perf_counter()
    programs_scanned = 0
    subsequences_considered = 0
    validation_executions = 0
    probe_executions = 0

    if guard is not None:
        for view in views.values():
            guard.assert_no_final_eval_fields(view, context="abstraction.view")
            guard.assert_examples_allowed(view.support, context="abstraction.support")
            guard.assert_examples_allowed(view.validation, context="abstraction.validation")

    verified: list[CandidateProgram] = []
    for candidate in candidates:
        view = views[candidate.task_id]
        result = validate_candidate(
            library, candidate, view, require_validation=require_validation, guard=guard
        )
        validation_executions += len(view.support) + len(view.validation)
        programs_scanned += 1
        if result.accepted:
            verified.append(candidate)

    tasks_for_frag: dict[tuple[str, ...], set[str]] = defaultdict(set)
    first_seen: dict[tuple[str, ...], int] = {}
    order = 0
    for candidate in verified:
        expanded = candidate.expanded or library.expand(candidate.program)
        for frag in _subsequences(expanded, min_len=min_len, max_len=max_len):
            subsequences_considered += 1
            tasks_for_frag[frag].add(candidate.task_id)
            if frag not in first_seen:
                first_seen[frag] = order
                order += 1

    ranked = sorted(
        tasks_for_frag,
        key=lambda frag: (
            -len(tasks_for_frag[frag]),
            -len(frag),
            first_seen[frag],
        ),
    )

    added: list[AbstractionDefinition] = []
    rejected: list[dict] = []
    existing = set(library.expansions)
    n_existing_macros = len(library.macros)

    for frag in ranked:
        if len(library.macros) - n_existing_macros >= max_abstractions or len(added) >= top_k:
            break
        task_ids = tuple(sorted(tasks_for_frag[frag]))
        task_count = len(task_ids)
        if task_count < min_task_count:
            rejected.append(
                {
                    "expansion": list(frag),
                    "reason": "insufficient_cross_task_support",
                    "task_count": task_count,
                }
            )
            continue
        if frag in existing:
            rejected.append({"expansion": list(frag), "reason": "already_in_library"})
            continue
        if not _probe_defined(frag, dsl_name=library.dsl_name):
            probe_executions += len(default_probes(library.dsl_name))
            rejected.append({"expansion": list(frag), "reason": "failed_probe_execution"})
            continue
        probe_executions += len(default_probes(library.dsl_name))

        independently_validated = True
        reason = "accepted"
        if require_validation:
            for task_id in task_ids:
                view = views[task_id]
                match = next(c for c in verified if c.task_id == task_id)
                result = validate_candidate(
                    library, match, view, require_validation=True, guard=guard
                )
                validation_executions += len(view.support) + len(view.validation)
                if not result.accepted:
                    independently_validated = False
                    reason = result.reason
                    break
        if not independently_validated:
            rejected.append(
                {
                    "expansion": list(frag),
                    "reason": reason,
                    "contributing_tasks": list(task_ids),
                }
            )
            continue

        name = library.add_abstraction(
            frag, contributing_tasks=task_ids, task_count=task_count
        )
        if name is None:
            rejected.append({"expansion": list(frag), "reason": "library_rejected"})
            continue
        existing.add(frag)
        added.append(
            AbstractionDefinition(
                name=name,
                expansion=frag,
                contributing_tasks=task_ids,
                task_count=task_count,
                length=len(frag),
                independently_validated=True,
                validation_reason="accepted",
                discovery_compute={},
            )
        )

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    compute = {
        "wall_ms": elapsed_ms,
        "programs_scanned": programs_scanned,
        "subsequences_considered": subsequences_considered,
        "validation_executions": validation_executions,
        "probe_executions": probe_executions,
        "n_verified_programs": len(verified),
        "n_added": len(added),
    }
    filled = [
        AbstractionDefinition(
            name=item.name,
            expansion=item.expansion,
            contributing_tasks=item.contributing_tasks,
            task_count=item.task_count,
            length=item.length,
            independently_validated=item.independently_validated,
            validation_reason=item.validation_reason,
            discovery_compute=compute,
        )
        for item in added
    ]
    return AbstractionDiscoveryReport(
        added=filled,
        rejected=rejected,
        compute=compute,
        n_verified_programs=len(verified),
    )


@dataclass
class AbstractionLog:
    reports: list[dict] = field(default_factory=list)

    def record(self, report: AbstractionDiscoveryReport) -> None:
        self.reports.append(report.to_dict())
