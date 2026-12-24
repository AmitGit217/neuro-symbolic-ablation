"""A6 daydreaming traceability and the four required controls."""

from __future__ import annotations

from library.library import Library
from neural.daydreaming import (
    DAYDREAM_CONTROLS,
    DaydreamGenerationParams,
    generate_daydream_batch,
)


def test_four_daydream_controls_exist():
    assert DAYDREAM_CONTROLS == (
        "none",
        "random",
        "library",
        "difficulty_controlled",
    )


def test_none_control_emits_no_synthetic_tasks():
    batch = generate_daydream_batch(
        Library(),
        DaydreamGenerationParams(
            mode="none", n_programs=4, n_examples=4, max_program_length=3, seed=0
        ),
    )
    assert batch.records == []
    assert batch.synthetic_data_volume["n_programs"] == 0


def test_library_daydreams_are_traceable(guard):
    library = Library()
    library.add_macro(("filter_pos", "sort_asc"), contributing_tasks=["a", "b"], task_count=2)
    params = DaydreamGenerationParams(
        mode="library",
        n_programs=6,
        n_examples=4,
        max_program_length=3,
        seed=7,
        source_wave=1,
    )
    batch = generate_daydream_batch(library, params, verified_depths=[2, 3], guard=guard)
    assert batch.records
    assert batch.seed == 7
    assert batch.generation_params["mode"] == "library"
    assert batch.diversity["n_programs"] == len(batch.records)
    assert batch.synthetic_data_volume["n_examples"] == 4 * len(batch.records)
    for rec in batch.records:
        assert rec.library_components
        assert rec.expansion
        assert rec.seed == 7
        assert rec.mode == "library"
        assert rec.generation_params["seed"] == 7
        assert rec.n_examples == 4
        for name in rec.library_components:
            assert name in library.names


def test_random_and_difficulty_controls_are_deterministic():
    library = Library()
    random_params = DaydreamGenerationParams(
        mode="random", n_programs=5, n_examples=4, max_program_length=3, seed=11
    )
    a = generate_daydream_batch(library, random_params)
    b = generate_daydream_batch(library, random_params)
    assert [r.expansion for r in a.records] == [r.expansion for r in b.records]
    for rec in a.records:
        assert all(name in library.names[:16] or name in rec.expansion for name in rec.program)

    diff_params = DaydreamGenerationParams(
        mode="difficulty_controlled",
        n_programs=5,
        n_examples=4,
        max_program_length=4,
        seed=3,
    )
    c = generate_daydream_batch(library, diff_params, verified_depths=[2, 2, 3])
    d = generate_daydream_batch(library, diff_params, verified_depths=[2, 2, 3])
    assert [r.program for r in c.records] == [r.program for r in d.records]
    if c.records:
        assert all(len(r.program) in {2, 3} for r in c.records)
