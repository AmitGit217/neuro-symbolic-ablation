"""Partial-credit and exact-match scoring, generalized per DSL data type."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from typing import Any, Sequence

from benchmark.values import flatten_numbers, freeze_value, values_equal


@dataclass(frozen=True)
class PartialCreditWeights:
    length: float = 0.25
    positional: float = 0.40
    jaccard: float = 0.35

    def validate(self) -> None:
        total = self.length + self.positional + self.jaccard
        if abs(total - 1.0) > 1e-9:
            raise ValueError(f"partial-credit weights must sum to 1, got {total}")
        if min(self.length, self.positional, self.jaccard) < 0:
            raise ValueError("partial-credit weights must be non-negative")


DEFAULT_WEIGHTS = PartialCreditWeights()


def _as_sequence(value: Any) -> list[Any]:
    if isinstance(value, str):
        return list(value)
    if isinstance(value, (list, tuple)):
        if value and isinstance(value[0], (list, tuple)):
            flat: list[Any] = []
            for row in value:
                flat.extend(list(row))
            return flat
        return list(value)
    return [value]


def sequence_similarity(
    predicted: Any,
    target: Any,
    weights: PartialCreditWeights = DEFAULT_WEIGHTS,
) -> float:
    if values_equal(predicted, target):
        return 1.0
    a = _as_sequence(predicted)
    b = _as_sequence(target)
    la, lb = len(a), len(b)
    len_s = 1 - abs(la - lb) / max(la, lb, 1)
    m = min(la, lb)
    if m:
        diffs = []
        for i in range(m):
            left, right = a[i], b[i]
            if isinstance(left, str) or isinstance(right, str):
                diffs.append(1.0 if left == right else 0.0)
            else:
                diffs.append(1.0 / (1.0 + abs(float(left) - float(right))))
        pos = sum(diffs) / m
    else:
        pos = 0.0
    ca, cb = Counter(a), Counter(b)
    inter = sum((ca & cb).values())
    union = sum((ca | cb).values())
    jac = inter / union if union else 1.0
    return weights.length * len_s + weights.positional * pos + weights.jaccard * jac


def list_similarity(
    predicted: Sequence[int],
    target: Sequence[int],
    weights: PartialCreditWeights = DEFAULT_WEIGHTS,
) -> float:
    return sequence_similarity(predicted, target, weights)


def numeric_similarity(predicted: Any, target: Any) -> float:
    if values_equal(predicted, target):
        return 1.0
    a = flatten_numbers(predicted)
    b = flatten_numbers(target)
    if not a and not b:
        return 1.0
    m = min(len(a), len(b))
    if m == 0:
        return 0.0
    pos = sum(1.0 / (1.0 + abs(a[i] - b[i])) for i in range(m)) / m
    len_s = 1 - abs(len(a) - len(b)) / max(len(a), len(b), 1)
    return 0.35 * len_s + 0.65 * pos


def grid_similarity(
    predicted: Any,
    target: Any,
    weights: PartialCreditWeights = DEFAULT_WEIGHTS,
) -> float:
    if values_equal(predicted, target):
        return 1.0
    try:
        pa = [list(row) for row in predicted]
        tb = [list(row) for row in target]
    except TypeError:
        return sequence_similarity(predicted, target, weights)
    shape_s = 1.0 if (len(pa), len(pa[0]) if pa else 0) == (len(tb), len(tb[0]) if tb else 0) else 0.4
    cell = sequence_similarity(pa, tb, weights)
    return 0.3 * shape_s + 0.7 * cell


def similarity_for(
    predicted: Any,
    target: Any,
    weights: PartialCreditWeights = DEFAULT_WEIGHTS,
    dsl: str | None = None,
) -> float:
    family = dsl or ""
    if family == "strings" or isinstance(predicted, str) or isinstance(target, str):
        return sequence_similarity(predicted, target, weights)
    if family == "grids" or (
        isinstance(predicted, (list, tuple)) and predicted and isinstance(predicted[0], (list, tuple))
    ):
        return grid_similarity(predicted, target, weights)
    if family == "arithmetic" or isinstance(predicted, (int, float)) or isinstance(target, (int, float)):
        return numeric_similarity(predicted, target)
    return sequence_similarity(predicted, target, weights)


def exact_match_score(predicted: Sequence[Any], targets: Sequence[Any]) -> float:
    if len(predicted) != len(targets):
        return 0.0
    return 1.0 if all(values_equal(p, t) for p, t in zip(predicted, targets)) else 0.0


def partial_score(
    outputs: Sequence[Any],
    targets: Sequence[Any],
    weights: PartialCreditWeights = DEFAULT_WEIGHTS,
    dsl: str | None = None,
) -> float:
    if not outputs:
        return 0.0
    return float(
        sum(similarity_for(o, t, weights, dsl=dsl) for o, t in zip(outputs, targets))
        / len(outputs)
    )


def adversarial_misleading_pair() -> tuple[list[int], list[int], list[int]]:
    """A near-miss that scores high on partial credit while remaining inexact.

    Target [1, 2, 3, 4]; near-miss [1, 2, 3, 5] shares length, most positions,
    and most of the multiset. A distant miss [9, 9, 9, 9] scores lower.
    """
    target = [1, 2, 3, 4]
    near_miss = [1, 2, 3, 5]
    distant = [9, 9, 9, 9]
    return target, near_miss, distant
