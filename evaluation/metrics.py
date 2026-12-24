"""Aggregate task-level records into arm metrics."""

from __future__ import annotations

from typing import Sequence


def _mean(values: Sequence[float]) -> float | None:
    if not values:
        return None
    return float(sum(values) / len(values))


def summarize_records(records: Sequence[dict]) -> dict:
    if not records:
        return {"n_tasks": 0}
    support = [1.0 if r.get("support_exact") else 0.0 for r in records]
    validation = [1.0 if r.get("validation_exact") else 0.0 for r in records]
    id_exact = [1.0 if r.get("id_exact") else 0.0 for r in records]
    ood_exact = [1.0 if r.get("ood_exact") else 0.0 for r in records]
    evals = [float(r.get("candidate_evaluations") or 0) for r in records]
    solved_evals = [
        float(r.get("candidate_evaluations") or 0) for r in records if r.get("id_exact")
    ]
    return {
        "n_tasks": len(records),
        "support_exact_rate": _mean(support),
        "validation_exact_rate": _mean(validation),
        "id_exact_rate": _mean(id_exact),
        "ood_exact_rate": _mean(ood_exact),
        "candidate_evaluations_mean": _mean(evals),
        "evals_per_solved_mean": _mean(solved_evals),
        "duplicates_removed_mean": _mean(
            [float(r.get("duplicates_removed") or 0) for r in records]
        ),
    }
