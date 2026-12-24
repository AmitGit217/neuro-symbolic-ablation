"""Partial-credit and exact-match scoring. Weights are configurable and frozen after development tuning."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from typing import Sequence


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


def list_similarity(
    predicted: Sequence[int],
    target: Sequence[int],
    weights: PartialCreditWeights = DEFAULT_WEIGHTS,
) -> float:
    a = list(predicted)
    b = list(target)
    if a == b:
        return 1.0
    la, lb = len(a), len(b)
    len_s = 1 - abs(la - lb) / max(la, lb, 1)
    m = min(la, lb)
    pos = (
        (sum(1.0 / (1.0 + abs(a[i] - b[i])) for i in range(m)) / m) if m else 0.0
    )
    ca, cb = Counter(a), Counter(b)
    inter = sum((ca & cb).values())
    union = sum((ca | cb).values())
    jac = inter / union if union else 1.0
    return weights.length * len_s + weights.positional * pos + weights.jaccard * jac


def exact_match_score(predicted: Sequence[Sequence[int]], targets: Sequence[Sequence[int]]) -> float:
    if len(predicted) != len(targets):
        return 0.0
    return 1.0 if all(list(p) == list(t) for p, t in zip(predicted, targets)) else 0.0


def partial_score(
    outputs: Sequence[Sequence[int]],
    targets: Sequence[Sequence[int]],
    weights: PartialCreditWeights = DEFAULT_WEIGHTS,
) -> float:
    if not outputs:
        return 0.0
    return float(
        sum(list_similarity(o, t, weights) for o, t in zip(outputs, targets)) / len(outputs)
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
