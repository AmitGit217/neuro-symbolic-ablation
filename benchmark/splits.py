"""Split names, seed ranges, and overlap checks."""

from __future__ import annotations

from collections.abc import Iterable, Sequence

from benchmark.types import Example, Task

SPLIT_META_TRAIN = "meta_train"
SPLIT_DEVELOPMENT = "development"
SPLIT_EVALUATION = "evaluation"

SPLIT_SEED_KEYS = {
    SPLIT_META_TRAIN: "meta_train_seeds",
    SPLIT_DEVELOPMENT: "development_seeds",
    SPLIT_EVALUATION: "evaluation_seeds",
}


def task_id_for(split: str, seed: int, index: int) -> str:
    return f"{split}:{seed}:{index:04d}"


def example_inputs(examples: Iterable[Example]) -> set[tuple[int, ...]]:
    return {ex.inputs for ex in examples}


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
                    f"{task.task_id}: {a} and {b} share inputs {sorted(overlap)[:3]}"
                )


def collect_task_ids(tasks: Sequence[Task]) -> set[str]:
    return {t.task_id for t in tasks}


def collect_example_fingerprints(tasks: Sequence[Task]) -> set[tuple]:
    found: set[tuple] = set()
    for task in tasks:
        for ex in task.all_examples():
            found.add((task.split, ex.inputs, ex.outputs))
    return found


def assert_split_isolation(
    meta_train: Sequence[Task],
    development: Sequence[Task],
    evaluation: Sequence[Task],
) -> None:
    groups = {
        SPLIT_META_TRAIN: meta_train,
        SPLIT_DEVELOPMENT: development,
        SPLIT_EVALUATION: evaluation,
    }
    ids = {name: collect_task_ids(tasks) for name, tasks in groups.items()}
    names = list(ids)
    for i, a in enumerate(names):
        for b in names[i + 1 :]:
            overlap = ids[a] & ids[b]
            if overlap:
                raise AssertionError(f"task id overlap between {a} and {b}: {overlap}")

    inputs_by_split: dict[str, set[tuple[int, ...]]] = {name: set() for name in groups}
    for name, tasks in groups.items():
        for task in tasks:
            if task.split != name:
                raise AssertionError(f"{task.task_id} stored under split {name}")
            assert_example_lists_disjoint(task)
            for ex in task.all_examples():
                inputs_by_split[name].add(ex.inputs)

    for i, a in enumerate(names):
        for b in names[i + 1 :]:
            overlap = inputs_by_split[a] & inputs_by_split[b]
            if overlap:
                raise AssertionError(
                    f"example-input overlap between {a} and {b}: {list(overlap)[:3]}"
                )

    # Validation examples must not collide with support or final tests globally
    # inside each split as well as across the lists already checked per task.
    for name, tasks in groups.items():
        support: set[tuple[int, ...]] = set()
        validation: set[tuple[int, ...]] = set()
        final: set[tuple[int, ...]] = set()
        for task in tasks:
            support |= example_inputs(task.support)
            validation |= example_inputs(task.validation)
            final |= example_inputs(task.id_test) | example_inputs(task.ood_test)
        if support & validation:
            raise AssertionError(f"{name}: support overlaps validation")
        if validation & final:
            raise AssertionError(f"{name}: validation overlaps final eval examples")
        if support & final:
            raise AssertionError(f"{name}: support overlaps final eval examples")
