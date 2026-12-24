"""Shared task and example types with explicit split views."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Sequence


IntList = tuple[int, ...]


def freeze_list(values: Sequence[int]) -> IntList:
    return tuple(int(v) for v in values)


@dataclass(frozen=True)
class Example:
    inputs: IntList
    outputs: IntList

    def as_pair(self) -> tuple[list[int], list[int]]:
        return list(self.inputs), list(self.outputs)

    def fingerprint(self) -> tuple[IntList, IntList]:
        return self.inputs, self.outputs


@dataclass(frozen=True)
class TaskPublicView:
    """Examples a searcher or trainer may see. Final ID/OOD tests are absent."""

    task_id: str
    split: str
    seed: int
    depth: int
    support: tuple[Example, ...]
    validation: tuple[Example, ...]


@dataclass(frozen=True)
class Task:
    task_id: str
    split: str
    seed: int
    index: int
    depth: int
    canon: tuple[str, ...]
    min_progs: tuple[tuple[str, ...], ...]
    contains_idiom: bool
    support: tuple[Example, ...]
    validation: tuple[Example, ...]
    id_test: tuple[Example, ...]
    ood_test: tuple[Example, ...]

    def public_view(self) -> TaskPublicView:
        return TaskPublicView(
            task_id=self.task_id,
            split=self.split,
            seed=self.seed,
            depth=self.depth,
            support=self.support,
            validation=self.validation,
        )

    def all_examples(self) -> tuple[Example, ...]:
        return self.support + self.validation + self.id_test + self.ood_test

    def to_canonical_dict(self) -> dict:
        def dump(examples: Iterable[Example]) -> list[dict]:
            return [
                {"inputs": list(ex.inputs), "outputs": list(ex.outputs)} for ex in examples
            ]

        return {
            "task_id": self.task_id,
            "split": self.split,
            "seed": self.seed,
            "index": self.index,
            "depth": self.depth,
            "canon": list(self.canon),
            "min_progs": [list(p) for p in self.min_progs],
            "contains_idiom": self.contains_idiom,
            "support": dump(self.support),
            "validation": dump(self.validation),
            "id_test": dump(self.id_test),
            "ood_test": dump(self.ood_test),
        }
