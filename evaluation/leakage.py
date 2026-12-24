"""Anti-leakage registry and detector.

Final ID/OOD examples are registered as forbidden. Search, training, macro
extraction, and daydreaming must call the guard before consuming examples.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Iterable, Sequence

from benchmark.types import Example, Task, TaskPublicView


class LeakageError(RuntimeError):
    """Raised when forbidden evaluation examples enter a non-evaluation path."""


def _fingerprint(example: Example) -> tuple[tuple[int, ...], tuple[int, ...]]:
    return example.inputs, example.outputs


def _coerce_example(item: Any) -> Example | None:
    if isinstance(item, Example):
        return item
    if isinstance(item, (list, tuple)) and len(item) == 2:
        left, right = item
        if isinstance(left, (list, tuple)) and isinstance(right, (list, tuple)):
            try:
                return Example(tuple(int(v) for v in left), tuple(int(v) for v in right))
            except (TypeError, ValueError):
                return None
    return None


@dataclass
class LeakageGuard:
    forbidden: set[tuple[tuple[int, ...], tuple[int, ...]]] = field(default_factory=set)
    forbidden_inputs: set[tuple[int, ...]] = field(default_factory=set)
    events: list[dict[str, Any]] = field(default_factory=list)
    enabled: bool = True

    def register_final_eval(self, tasks: Sequence[Task]) -> None:
        for task in tasks:
            for example in task.id_test + task.ood_test:
                self.forbidden.add(_fingerprint(example))
                self.forbidden_inputs.add(example.inputs)

    def register_examples(self, examples: Iterable[Example]) -> None:
        for example in examples:
            self.forbidden.add(_fingerprint(example))
            self.forbidden_inputs.add(example.inputs)

    def detect(self, examples: Iterable[Any], context: str) -> list[dict[str, Any]]:
        hits: list[dict[str, Any]] = []
        for item in examples:
            example = _coerce_example(item)
            if example is None:
                continue
            fp = _fingerprint(example)
            if fp in self.forbidden or example.inputs in self.forbidden_inputs:
                hits.append(
                    {
                        "context": context,
                        "inputs": list(example.inputs),
                        "outputs": list(example.outputs),
                    }
                )
        return hits

    def assert_examples_allowed(self, examples: Iterable[Any], context: str) -> None:
        if not self.enabled:
            return
        hits = self.detect(examples, context)
        if hits:
            self.events.extend(hits)
            raise LeakageError(
                f"final evaluation examples entered {context}: {len(hits)} hit(s)"
            )

    def assert_no_final_eval_fields(self, obj: Any, context: str) -> None:
        if not self.enabled:
            return
        if isinstance(obj, Task):
            self.events.append({"context": context, "reason": "full Task object"})
            raise LeakageError(
                f"{context} received a full Task, which carries final ID/OOD examples"
            )
        if isinstance(obj, TaskPublicView):
            return
        if hasattr(obj, "id_test") or hasattr(obj, "ood_test"):
            raise LeakageError(f"{context} received an object with final eval fields")

    def scan_mapping(self, payload: dict[str, Any], context: str) -> None:
        """Walk a nested mapping and flag any forbidden examples."""
        stack: list[Any] = [payload]
        collected: list[Any] = []
        while stack:
            current = stack.pop()
            if isinstance(current, dict):
                if "id_test" in current or "ood_test" in current:
                    raise LeakageError(f"{context} mapping contains final eval keys")
                stack.extend(current.values())
            elif isinstance(current, (list, tuple)):
                example = _coerce_example(current)
                if example is not None:
                    collected.append(example)
                else:
                    stack.extend(current)
            elif isinstance(current, Example):
                collected.append(current)
        self.assert_examples_allowed(collected, context)

    def inject_and_detect(self, leaked_examples: Sequence[Example], context: str) -> bool:
        """Used by the deliberate-leakage test. Returns True if the detector fires."""
        hits = self.detect(leaked_examples, context)
        return bool(hits)
