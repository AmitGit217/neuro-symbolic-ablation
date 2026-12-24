"""Validate candidate programs before they may contribute macros."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

from benchmark.types import Example, TaskPublicView
from benchmark.values import values_equal
from evaluation.leakage import LeakageGuard
from library.library import Library


@dataclass(frozen=True)
class CandidateProgram:
    task_id: str
    program: tuple[int, ...]
    expanded: tuple[str, ...]


@dataclass(frozen=True)
class ValidationResult:
    task_id: str
    support_exact: bool
    validation_exact: bool
    accepted: bool
    reason: str


def _exact(library: Library, program: Sequence[int], examples: Sequence[Example]) -> bool:
    for example in examples:
        pred = library.run(program, example.inputs)
        if not values_equal(pred, example.outputs):
            return False
    return True


def validate_candidate(
    library: Library,
    candidate: CandidateProgram,
    view: TaskPublicView,
    require_validation: bool,
    guard: LeakageGuard | None = None,
) -> ValidationResult:
    if guard is not None:
        guard.assert_examples_allowed(view.support, context="macro_validation.support")
        guard.assert_examples_allowed(view.validation, context="macro_validation.validation")
        guard.assert_no_final_eval_fields(view, context="macro_validation.view")
    if candidate.task_id != view.task_id:
        raise ValueError("candidate task_id does not match public view")
    support_exact = _exact(library, candidate.program, view.support)
    validation_exact = _exact(library, candidate.program, view.validation)
    if not support_exact:
        return ValidationResult(
            task_id=view.task_id,
            support_exact=False,
            validation_exact=validation_exact,
            accepted=False,
            reason="failed_support",
        )
    if require_validation and not validation_exact:
        return ValidationResult(
            task_id=view.task_id,
            support_exact=True,
            validation_exact=False,
            accepted=False,
            reason="failed_independent_validation",
        )
    return ValidationResult(
        task_id=view.task_id,
        support_exact=True,
        validation_exact=validation_exact,
        accepted=True,
        reason="accepted",
    )
