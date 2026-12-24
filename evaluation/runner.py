"""Run Phase 1 symbolic arms on public task views and score afterwards."""

from __future__ import annotations

from typing import Sequence

from benchmark.types import Task, TaskPublicView
from evaluation.evaluator import evaluate_program
from evaluation.leakage import LeakageGuard
from library.library import Library
from library.macro_extraction import compress_library
from library.macro_validation import CandidateProgram
from search.best_first import search_best_first
from search.bfs import search_bfs
from search.deduplication import Deduper
from search.scoring import PartialCreditWeights
from search.search_trace import SearchTrace, validate_trace


def _finalize_trace(task: Task, library: Library, program, trace: SearchTrace) -> dict:
    support = evaluate_program(library, program, task.support)
    validation = evaluate_program(library, program, task.validation)
    id_metrics = evaluate_program(library, program, task.id_test)
    ood_metrics = evaluate_program(library, program, task.ood_test)
    trace.support_exact = bool(support["all_exact"])
    trace.validation_exact = bool(validation["all_exact"])
    trace.id_exact = bool(id_metrics["all_exact"])
    trace.ood_exact = bool(ood_metrics["all_exact"])
    payload = trace.to_dict()
    validate_trace(payload)
    payload["id_example_exact"] = id_metrics["example_exact"]
    payload["ood_example_exact"] = ood_metrics["example_exact"]
    return payload


def run_symbolic_arm(
    arm_id: str,
    tasks: Sequence[Task],
    budget: int,
    max_program_length: int,
    weights: PartialCreditWeights | None = None,
    depth_penalty: float = 0.2,
    use_library: bool = False,
    require_validation: bool = True,
    deduplicate: bool = False,
    behavioral_dedup: bool = False,
    guard: LeakageGuard | None = None,
) -> tuple[list[dict], Library]:
    dsl_name = tasks[0].dsl if tasks else "lists"
    library = Library(dsl_name=dsl_name)
    records: list[dict] = []
    views: dict[str, TaskPublicView] = {}
    accepted: list[CandidateProgram] = []
    weights = weights or PartialCreditWeights()

    for task in tasks:
        view = task.public_view()
        views[task.task_id] = view
        deduper = None
        if deduplicate:
            deduper = Deduper(
                library=library,
                syntactic=True,
                behavioral=behavioral_dedup,
            )
        if arm_id == "A0":
            program, trace = search_bfs(
                library,
                view,
                budget=budget,
                max_program_length=max_program_length,
                arm=arm_id,
                guard=guard,
                deduper=deduper,
            )
        else:
            objective = "exact_match" if arm_id == "A1_exact" else "partial_credit"
            program, trace = search_best_first(
                library,
                view,
                budget=budget,
                max_program_length=max_program_length,
                objective=objective,
                weights=weights,
                depth_penalty=depth_penalty,
                arm=arm_id,
                guard=guard,
                deduper=deduper,
            )
        record = _finalize_trace(task, library, program, trace)
        records.append(record)
        if program is not None:
            accepted.append(
                CandidateProgram(
                    task_id=task.task_id,
                    program=program,
                    expanded=library.expand(program),
                )
            )

    if use_library and accepted:
        compress_library(
            library,
            accepted,
            views,
            require_validation=require_validation,
            guard=guard,
        )
    return records, library
