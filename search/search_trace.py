"""Auditable JSON search traces."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any


TRACE_FIELDS = (
    "task_id",
    "arm",
    "seed",
    "candidate_evaluations",
    "unique_states",
    "duplicates_removed",
    "selected_program",
    "support_exact",
    "validation_exact",
    "id_exact",
    "ood_exact",
    "elapsed_ms",
)


@dataclass
class SearchTrace:
    task_id: str
    arm: str
    seed: int
    candidate_evaluations: int = 0
    unique_states: int = 0
    duplicates_removed: int = 0
    selected_program: list[str] | None = None
    support_exact: bool = False
    validation_exact: bool = False
    id_exact: bool = False
    ood_exact: bool = False
    elapsed_ms: float = 0.0
    events: list[dict[str, Any]] = field(default_factory=list)
    primitive_ops: int = 0
    dedup_compute: int = 0
    expanded_program: list[str] | None = None
    neural_evals: int = 0

    def log(self, event: dict[str, Any]) -> None:
        self.events.append(event)

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        return payload

    def write_json(self, path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as handle:
            json.dump(self.to_dict(), handle, indent=2, sort_keys=True)


def validate_trace(payload: dict[str, Any]) -> None:
    missing = [field for field in TRACE_FIELDS if field not in payload]
    if missing:
        raise ValueError(f"trace missing fields: {missing}")
    if not isinstance(payload["task_id"], str):
        raise TypeError("task_id must be str")
    if not isinstance(payload["arm"], str):
        raise TypeError("arm must be str")
    if not isinstance(payload["seed"], int):
        raise TypeError("seed must be int")
    for key in (
        "candidate_evaluations",
        "unique_states",
        "duplicates_removed",
    ):
        if not isinstance(payload[key], int):
            raise TypeError(f"{key} must be int")
    for key in ("support_exact", "validation_exact", "id_exact", "ood_exact"):
        if not isinstance(payload[key], bool):
            raise TypeError(f"{key} must be bool")
    if payload["selected_program"] is not None and not isinstance(
        payload["selected_program"], list
    ):
        raise TypeError("selected_program must be a list or null")
    if not isinstance(payload["elapsed_ms"], (int, float)):
        raise TypeError("elapsed_ms must be numeric")
