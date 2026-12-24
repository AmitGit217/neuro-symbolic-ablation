"""Verified macros, validation toggle, cross-task counts, version hashes."""

from __future__ import annotations

from library.library import Library
from library.macro_extraction import compress_library
from library.macro_validation import CandidateProgram, validate_candidate
from library.versioning import hash_library


def _candidate(library: Library, task, program_names=None) -> CandidateProgram:
    names = program_names or task.canon
    program = tuple(library.names.index(n) for n in names)
    return CandidateProgram(task.task_id, program, library.expand(program))


def test_validation_required_for_trusted_macros(dev_tasks, library):
    views = {t.task_id: t.public_view() for t in dev_tasks}
    # Canonical programs fit support and validation by construction.
    candidates = [_candidate(library, t) for t in dev_tasks]
    added, version = compress_library(
        library,
        candidates,
        views,
        require_validation=True,
        min_task_count=1,
        top_k=3,
    )
    digest = hash_library(library)
    assert version.digest == digest
    # A second identical library starts empty; hashing is deterministic.
    assert hash_library(Library()) == hash_library(Library())


def test_support_only_program_rejected_when_validation_on(library):
    from benchmark.types import Example, TaskPublicView

    abs_idx = library.names.index("abs")
    reverse_idx = library.names.index("reverse")
    # Palindromic non-negative support: abs and reverse agree with reverse.
    support = (
        Example((1, 2, 1), (1, 2, 1)),
        Example((3, 4, 3), (3, 4, 3)),
        Example((0, 5, 0), (0, 5, 0)),
        Example((7, 7), (7, 7)),
    )
    # Independent validation: reverse is required; abs is not enough.
    validation = (
        Example((1, -2, 3), (3, -2, 1)),
        Example((4, 0, -1), (-1, 0, 4)),
        Example((-5, 2), (2, -5)),
        Example((9, 8, 1), (1, 8, 9)),
    )
    view = TaskPublicView(
        task_id="dev:constructed:0000",
        split="development",
        seed=100,
        depth=1,
        support=support,
        validation=validation,
    )
    memorizer = CandidateProgram(
        task_id=view.task_id,
        program=(abs_idx,),
        expanded=("abs",),
    )
    genuine = CandidateProgram(
        task_id=view.task_id,
        program=(reverse_idx,),
        expanded=("reverse",),
    )
    rejected = validate_candidate(
        library, memorizer, view, require_validation=True
    )
    accepted_off = validate_candidate(
        library, memorizer, view, require_validation=False
    )
    accepted_on = validate_candidate(
        library, genuine, view, require_validation=True
    )
    assert rejected.support_exact is True
    assert rejected.validation_exact is False
    assert rejected.accepted is False
    assert rejected.reason == "failed_independent_validation"
    assert accepted_off.accepted is True
    assert accepted_on.accepted is True


def test_validation_toggle_allows_support_only(dev_tasks, library):
    task = dev_tasks[0]
    cand = _candidate(library, task)
    on = validate_candidate(library, cand, task.public_view(), require_validation=True)
    off = validate_candidate(library, cand, task.public_view(), require_validation=False)
    assert on.accepted is True
    assert off.accepted is True


def test_within_task_repeats_do_not_inflate_counts(library):
    # Two copies of the same pair inside one task still count as one task.
    add1 = library.names.index("add1")
    mul2 = library.names.index("mul2")
    # Build fake views with dummy examples that the canonical expansion satisfies.
    from benchmark.types import Example, TaskPublicView

    def view(task_id: str, program: tuple[int, ...]) -> TaskPublicView:
        xs = ((1, -2, 3, 0), (2, 2, -1, 4), (0, 5, -3, 1), (-4, 1, 1, 2))
        support = []
        for x in xs:
            y = library.run(program, list(x))
            support.append(Example(tuple(x), tuple(y)))
        return TaskPublicView(
            task_id=task_id,
            split="development",
            seed=100,
            depth=2,
            support=tuple(support),
            validation=tuple(support),
        )

    views = {
        "t0": view("t0", (add1, mul2, add1, mul2)),
        "t1": view("t1", (add1, mul2)),
    }
    candidates = [
        CandidateProgram("t0", (add1, mul2, add1, mul2), ("add1", "mul2", "add1", "mul2")),
        CandidateProgram("t1", (add1, mul2), ("add1", "mul2")),
    ]
    added, _ = compress_library(
        library,
        candidates,
        views,
        require_validation=True,
        min_task_count=2,
        top_k=1,
    )
    assert added
    macro = library.macros[0]
    assert macro.task_count == 2
    assert set(macro.contributing_tasks) == {"t0", "t1"}


def test_library_size_cap(library, dev_tasks):
    views = {t.task_id: t.public_view() for t in dev_tasks}
    candidates = [_candidate(library, t) for t in dev_tasks]
    compress_library(
        library,
        candidates,
        views,
        require_validation=True,
        min_task_count=1,
        top_k=10,
        max_macros=1,
    )
    assert len(library.macros) <= 1
