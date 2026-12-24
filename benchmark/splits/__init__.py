"""Split names, seed ranges, condition tags, and overlap checks."""

from __future__ import annotations

from collections.abc import Iterable, Sequence

from benchmark.splits.conditions import (
    ALL_CONDITIONS,
    CONDITION_DOCS,
    CROSS_DSL,
    HIGH_IDIOM_REUSE,
    LARGER_VALUES,
    LONGER_INPUTS,
    NO_IDIOMS,
    STANDARD_IID,
    UNSEEN_COMPOSITIONS,
    assert_known_condition,
)
from benchmark.types import Example, Task
from benchmark.values import freeze_value

SPLIT_META_TRAIN = "meta_train"
SPLIT_DEVELOPMENT = "development"
SPLIT_VALIDATION = "validation"
SPLIT_EVALUATION = "evaluation"

SPLIT_SEED_KEYS = {
    SPLIT_META_TRAIN: "meta_train_seeds",
    SPLIT_DEVELOPMENT: "development_seeds",
    SPLIT_VALIDATION: "validation_seeds",
    SPLIT_EVALUATION: "evaluation_seeds",
}


def task_id_for(split: str, seed: int, index: int, dsl: str | None = None) -> str:
    if dsl and dsl != "lists":
        return f"{split}:{dsl}:{seed}:{index:04d}"
    if dsl == "lists":
        return f"{split}:lists:{seed}:{index:04d}"
    return f"{split}:{seed}:{index:04d}"


def example_inputs(examples: Iterable[Example]) -> set:
    return {freeze_value(ex.inputs) for ex in examples}


def assert_example_lists_disjoint(task: Task) -> None:
    groups = {
        "support": example_inputs(task.support),
        "validation": example_inputs(task.validation),
        "id_test": example_inputs(task.id_test),
        "ood_test": example_inputs(task.ood_test),
    }
    names = list(groups)
    for i, a in enumerate(names):
        for b in names[i + 1 :]:
            overlap = groups[a] & groups[b]
            if overlap:
                raise AssertionError(
                    f"{task.task_id}: {a} and {b} share inputs {list(overlap)[:3]}"
                )


def collect_task_ids(tasks: Sequence[Task]) -> set[str]:
    return {t.task_id for t in tasks}


def collect_example_fingerprints(tasks: Sequence[Task]) -> set[tuple]:
    found: set[tuple] = set()
    for task in tasks:
        for ex in task.all_examples():
            found.add((task.split, freeze_value(ex.inputs), freeze_value(ex.outputs)))
    return found


def _inputs_by_split(groups: dict[str, Sequence[Task]]) -> dict[str, set]:
    inputs_by_split: dict[str, set] = {name: set() for name in groups}
    for name, tasks in groups.items():
        for task in tasks:
            if task.split != name:
                raise AssertionError(f"{task.task_id} stored under split {name}")
            assert_example_lists_disjoint(task)
            for ex in task.all_examples():
                inputs_by_split[name].add((task.dsl, freeze_value(ex.inputs)))
    return inputs_by_split


def assert_split_isolation(*split_groups: Sequence[Task], names: Sequence[str] | None = None) -> None:
    """Accept the Phase 1 three-split call or an explicit name/group pairing."""
    if names is None:
        if len(split_groups) == 3:
            labels = (SPLIT_META_TRAIN, SPLIT_DEVELOPMENT, SPLIT_EVALUATION)
        elif len(split_groups) == 4:
            labels = (
                SPLIT_META_TRAIN,
                SPLIT_DEVELOPMENT,
                SPLIT_VALIDATION,
                SPLIT_EVALUATION,
            )
        else:
            raise TypeError("assert_split_isolation expects 3 or 4 task sequences")
        groups = {label: tasks for label, tasks in zip(labels, split_groups)}
    else:
        if len(names) != len(split_groups):
            raise TypeError("names and split groups must have the same length")
        groups = {label: tasks for label, tasks in zip(names, split_groups)}

    ids = {name: collect_task_ids(tasks) for name, tasks in groups.items()}
    labels = list(ids)
    for i, a in enumerate(labels):
        for b in labels[i + 1 :]:
            overlap = ids[a] & ids[b]
            if overlap:
                raise AssertionError(f"task id overlap between {a} and {b}: {overlap}")

    inputs_by_split = _inputs_by_split(groups)
    for i, a in enumerate(labels):
        for b in labels[i + 1 :]:
            overlap = inputs_by_split[a] & inputs_by_split[b]
            if overlap:
                raise AssertionError(
                    f"example-input overlap between {a} and {b}: {list(overlap)[:3]}"
                )

    for name, tasks in groups.items():
        support: set = set()
        validation: set = set()
        final: set = set()
        for task in tasks:
            support |= {(task.dsl, item) for item in example_inputs(task.support)}
            validation |= {(task.dsl, item) for item in example_inputs(task.validation)}
            final |= {
                (task.dsl, item)
                for item in example_inputs(task.id_test) | example_inputs(task.ood_test)
            }
        if support & validation:
            raise AssertionError(f"{name}: support overlaps validation")
        if validation & final:
            raise AssertionError(f"{name}: validation overlaps final eval examples")
        if support & final:
            raise AssertionError(f"{name}: support overlaps final eval examples")


__all__ = [
    "ALL_CONDITIONS",
    "CONDITION_DOCS",
    "CROSS_DSL",
    "HIGH_IDIOM_REUSE",
    "LARGER_VALUES",
    "LONGER_INPUTS",
    "NO_IDIOMS",
    "SPLIT_DEVELOPMENT",
    "SPLIT_EVALUATION",
    "SPLIT_META_TRAIN",
    "SPLIT_SEED_KEYS",
    "SPLIT_VALIDATION",
    "STANDARD_IID",
    "UNSEEN_COMPOSITIONS",
    "assert_example_lists_disjoint",
    "assert_known_condition",
    "assert_split_isolation",
    "collect_example_fingerprints",
    "collect_task_ids",
    "example_inputs",
    "task_id_for",
]
