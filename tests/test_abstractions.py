"""A7 abstraction validation, traceability, and independence from A2 pair macros."""

from __future__ import annotations

from library.library import Library
from library.macro_validation import CandidateProgram
from neural.abstraction_model import discover_abstractions


def test_abstractions_are_validated_and_traceable(dev_tasks, guard, library):
    views = {t.task_id: t.public_view() for t in dev_tasks}
    candidates = []
    for task in dev_tasks:
        program = tuple(library.names.index(name) for name in task.canon)
        candidates.append(
            CandidateProgram(
                task_id=task.task_id,
                program=program,
                expanded=library.expand(program),
            )
        )
    report = discover_abstractions(
        library,
        candidates,
        views,
        require_validation=True,
        min_task_count=1,
        top_k=4,
        guard=guard,
    )
    assert report.compute["programs_scanned"] == len(candidates)
    assert "wall_ms" in report.compute
    assert report.n_verified_programs >= 1
    for item in report.added:
        assert item.name.startswith("A[")
        assert item.independently_validated is True
        assert item.expansion
        assert item.contributing_tasks
        assert item.discovery_compute["n_added"] == len(report.added)
        assert item.name in library.names
        assert library.expand_names((item.name,)) == item.expansion


def test_abstractions_are_not_restricted_to_pairs(library):
    # Frequent mining considers length >= 2 and may keep longer fragments.
    from neural.abstraction_model import _subsequences

    frags = _subsequences(("filter_pos", "sort_asc", "diff"), min_len=2, max_len=5)
    assert ("filter_pos", "sort_asc") in frags
    assert ("filter_pos", "sort_asc", "diff") in frags
    assert all(len(frag) >= 2 for frag in frags)


def test_a7_does_not_require_a2_macros(dev_tasks, guard):
    library = Library()
    views = {t.task_id: t.public_view() for t in dev_tasks}
    candidates = []
    for task in dev_tasks:
        program = tuple(library.names.index(name) for name in task.canon)
        candidates.append(
            CandidateProgram(
                task_id=task.task_id,
                program=program,
                expanded=tuple(task.canon),
            )
        )
    discover_abstractions(
        library, candidates, views, require_validation=True, min_task_count=1, guard=guard
    )
    assert all(not name.startswith("M[") for name in library.names)
