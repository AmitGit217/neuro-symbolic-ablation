"""Score programs or neural predictions on a single example split."""

from __future__ import annotations

from typing import Sequence

from benchmark.types import Example
from library.library import Library


def example_exact(pred: Sequence[int], true: Sequence[int]) -> bool:
    return list(pred) == list(true)


def element_accuracy(pred: Sequence[int], true: Sequence[int]) -> float:
    n = max(len(pred), len(true), 1)
    matched = sum(1 for i in range(min(len(pred), len(true))) if pred[i] == true[i])
    return matched / n


def evaluate_program(
    library: Library, program: Sequence[int] | None, examples: Sequence[Example]
) -> dict:
    if program is None:
        return {
            "example_exact": 0.0,
            "element": 0.0,
            "all_exact": False,
            "n": len(examples),
        }
    exacts: list[int] = []
    elements: list[float] = []
    for example in examples:
        try:
            pred = library.run(program, list(example.inputs))
        except Exception:
            pred = []
        exacts.append(int(example_exact(pred, example.outputs)))
        elements.append(element_accuracy(pred, example.outputs))
    n = max(len(examples), 1)
    return {
        "example_exact": sum(exacts) / n,
        "element": sum(elements) / n,
        "all_exact": bool(exacts) and all(exacts),
        "n": len(examples),
    }


def evaluate_predictions(
    predictions: Sequence[Sequence[int]], examples: Sequence[Example]
) -> dict:
    exacts: list[int] = []
    elements: list[float] = []
    for pred, example in zip(predictions, examples):
        exacts.append(int(example_exact(pred, example.outputs)))
        elements.append(element_accuracy(pred, example.outputs))
    n = max(len(examples), 1)
    return {
        "example_exact": sum(exacts) / n if examples else 0.0,
        "element": sum(elements) / n if examples else 0.0,
        "all_exact": bool(exacts) and all(exacts),
        "n": len(examples),
    }
