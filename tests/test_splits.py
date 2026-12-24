"""Split isolation and bit-for-bit deterministic generation."""

from __future__ import annotations

from benchmark.generator import generate_bundle, generate_split, hash_tasks
from benchmark.splits import (
    SPLIT_DEVELOPMENT,
    SPLIT_EVALUATION,
    SPLIT_META_TRAIN,
    assert_split_isolation,
)


def test_bundle_splits_are_disjoint(tiny_config):
    bundle = generate_bundle(
        tiny_config,
        meta_train_seeds=[200],
        development_seeds=[100],
        evaluation_seeds=[0],
    )
    assert_split_isolation(bundle.meta_train, bundle.development, bundle.evaluation)
    meta_ids = {t.task_id for t in bundle.meta_train}
    dev_ids = {t.task_id for t in bundle.development}
    eval_ids = {t.task_id for t in bundle.evaluation}
    assert meta_ids.isdisjoint(dev_ids)
    assert meta_ids.isdisjoint(eval_ids)
    assert dev_ids.isdisjoint(eval_ids)
    assert all(t.split == SPLIT_META_TRAIN for t in bundle.meta_train)
    assert all(t.split == SPLIT_DEVELOPMENT for t in bundle.development)
    assert all(t.split == SPLIT_EVALUATION for t in bundle.evaluation)


def test_within_task_example_groups_are_disjoint(tiny_config):
    tasks = generate_split(SPLIT_DEVELOPMENT, 101, tiny_config)
    for task in tasks:
        support = {ex.inputs for ex in task.support}
        validation = {ex.inputs for ex in task.validation}
        id_test = {ex.inputs for ex in task.id_test}
        ood_test = {ex.inputs for ex in task.ood_test}
        assert support.isdisjoint(validation)
        assert support.isdisjoint(id_test)
        assert support.isdisjoint(ood_test)
        assert validation.isdisjoint(id_test)
        assert validation.isdisjoint(ood_test)
        assert id_test.isdisjoint(ood_test)
        assert len(task.support) == 4
        assert len(task.validation) == 4
        assert len(task.id_test) == 4
        assert len(task.ood_test) == 4


def test_fixed_seed_bit_identical(tiny_config):
    a = generate_split(SPLIT_EVALUATION, 3, tiny_config)
    b = generate_split(SPLIT_EVALUATION, 3, tiny_config)
    assert hash_tasks(a) == hash_tasks(b)
    assert [t.to_canonical_dict() for t in a] == [t.to_canonical_dict() for t in b]


def test_different_seeds_differ(tiny_config):
    a = generate_split(SPLIT_EVALUATION, 0, tiny_config)
    b = generate_split(SPLIT_EVALUATION, 1, tiny_config)
    assert hash_tasks(a) != hash_tasks(b)


def test_public_view_hides_final_eval(dev_tasks):
    view = dev_tasks[0].public_view()
    assert not hasattr(view, "id_test")
    assert not hasattr(view, "ood_test")
    assert view.support == dev_tasks[0].support
    assert view.validation == dev_tasks[0].validation
