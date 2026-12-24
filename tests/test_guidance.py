"""A5 guidance anti-leakage: no target programs, eval outputs, or task ids."""

from __future__ import annotations

import inspect

import pytest

from benchmark.types import Example
from evaluation.leakage import LeakageError
from neural.guidance import (
    NeuralGuide,
    VerifiedGuideSample,
    refuse_forbidden_training_payload,
    samples_from_verified_programs,
    train_guide,
)
from search.best_first import search_best_first
from library.library import Library


def test_score_expansion_interface_has_no_task_id_or_targets():
    params = inspect.signature(NeuralGuide.score_expansion).parameters
    assert list(params) == [
        "self",
        "support_examples",
        "partial_program",
        "candidate_primitive",
    ]
    for forbidden in ("task_id", "tid", "canon", "id_test", "ood_test", "target_program"):
        assert forbidden not in params
    report = NeuralGuide().architecture_report()
    assert report["uses_task_id"] is False
    assert "task_id" not in report["inference_inputs"]


def test_guidance_training_rejects_unvalidated_and_hidden_targets(dev_tasks, guard):
    view = dev_tasks[0].public_view()
    bad = VerifiedGuideSample(
        support=tuple(view.support),
        program=("add1",),
        independently_validated=False,
        source_wave=1,
        source_split="development",
    )
    with pytest.raises(LeakageError):
        train_guide(NeuralGuide(), [bad], epochs=1, lr=0.01, seed=0, guard=guard)

    with pytest.raises(LeakageError):
        refuse_forbidden_training_payload(dev_tasks[0])
    with pytest.raises(LeakageError):
        refuse_forbidden_training_payload({"canon": list(dev_tasks[0].canon)})
    with pytest.raises(LeakageError):
        refuse_forbidden_training_payload({"id_test": []})
    with pytest.raises(LeakageError):
        refuse_forbidden_training_payload({"task_id": dev_tasks[0].task_id})


def test_guidance_training_uses_support_only(dev_tasks, guard):
    views = [t.public_view() for t in dev_tasks]
    programs = [tuple(t.canon) for t in dev_tasks]
    flags = [True] * len(dev_tasks)
    samples = samples_from_verified_programs(
        views, programs, flags, source_wave=1, source_split="development", guard=guard
    )
    assert samples
    for sample in samples:
        assert not hasattr(sample, "task_id")
        assert sample.independently_validated is True
        for example in sample.support:
            assert isinstance(example, Example)
    guide = NeuralGuide(hidden=16)
    report = train_guide(
        guide,
        samples,
        epochs=1,
        lr=0.01,
        seed=0,
        library_names=list(Library().names),
        library_expansions=list(Library().expansions),
        guard=guard,
    )
    assert report["n_samples"] == len(samples)
    score = guide.score_expansion(samples[0].support, (), "add1")
    assert isinstance(score, float)


def test_guided_search_does_not_receive_eval_examples(dev_tasks, guard):
    guide = NeuralGuide(hidden=16)
    view = dev_tasks[0].public_view()
    search_best_first(
        Library(),
        view,
        budget=30,
        max_program_length=2,
        guard=guard,
        guidance=guide,
    )
    assert guard.events == []
