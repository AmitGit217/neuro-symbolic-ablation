"""Paired statistical analysis for identical task instances grouped by seed."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Iterable, Sequence

import numpy as np

PRIMARY_COMPARISONS = (
    ("A1", "A0"),
    ("A2", "A1"),
    ("A3", "A2"),
    ("A5", "A3"),
    ("A6", "A5"),
    ("A7", "A3"),
)


@dataclass(frozen=True)
class PairedComparison:
    treatment: str
    control: str
    metric: str
    n_seeds: int
    n_tasks: int
    mean_difference: float
    std_difference: float
    ci95_low: float
    ci95_high: float
    p_value: float
    p_holm: float
    cohens_dz: float
    treatment_mean: float
    control_mean: float

    def to_dict(self) -> dict:
        return asdict(self)


def _as_float_metric(record: dict, metric: str) -> float:
    value = record.get(metric)
    if isinstance(value, bool):
        return 1.0 if value else 0.0
    if value is None:
        return 0.0
    return float(value)


def index_records(records: Sequence[dict]) -> dict[tuple[int, str], dict]:
    indexed: dict[tuple[int, str], dict] = {}
    for rec in records:
        indexed[(int(rec["seed"]), str(rec["task_id"]))] = rec
    return indexed


def paired_task_differences(
    treatment: Sequence[dict],
    control: Sequence[dict],
    metric: str = "id_exact",
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[int]]:
    left = index_records(treatment)
    right = index_records(control)
    keys = sorted(set(left) & set(right))
    if not keys:
        raise ValueError("no paired task instances")
    t_vals = []
    c_vals = []
    seeds = []
    for key in keys:
        t_vals.append(_as_float_metric(left[key], metric))
        c_vals.append(_as_float_metric(right[key], metric))
        seeds.append(key[0])
    t_arr = np.asarray(t_vals, dtype=np.float64)
    c_arr = np.asarray(c_vals, dtype=np.float64)
    return t_arr, c_arr, t_arr - c_arr, seeds


def seed_grouped_differences(
    treatment: Sequence[dict],
    control: Sequence[dict],
    metric: str = "id_exact",
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    t_arr, c_arr, diffs, seeds = paired_task_differences(treatment, control, metric)
    by_seed: dict[int, list[float]] = {}
    t_seed: dict[int, list[float]] = {}
    c_seed: dict[int, list[float]] = {}
    for diff, t_val, c_val, seed in zip(diffs, t_arr, c_arr, seeds):
        by_seed.setdefault(seed, []).append(float(diff))
        t_seed.setdefault(seed, []).append(float(t_val))
        c_seed.setdefault(seed, []).append(float(c_val))
    ordered = sorted(by_seed)
    seed_diffs = np.asarray([float(np.mean(by_seed[s])) for s in ordered], dtype=np.float64)
    seed_t = np.asarray([float(np.mean(t_seed[s])) for s in ordered], dtype=np.float64)
    seed_c = np.asarray([float(np.mean(c_seed[s])) for s in ordered], dtype=np.float64)
    return seed_t, seed_c, seed_diffs


def paired_bootstrap_ci(
    differences: Sequence[float],
    n_boot: int = 2000,
    seed: int = 0,
    alpha: float = 0.05,
) -> tuple[float, float, float]:
    diffs = np.asarray(list(differences), dtype=np.float64)
    if diffs.size == 0:
        raise ValueError("bootstrap requires at least one paired difference")
    rng = np.random.default_rng(seed)
    means = np.empty(n_boot, dtype=np.float64)
    n = diffs.size
    for i in range(n_boot):
        sample = diffs[rng.integers(0, n, n)]
        means[i] = float(sample.mean())
    lo = float(np.quantile(means, alpha / 2.0))
    hi = float(np.quantile(means, 1.0 - alpha / 2.0))
    observed = float(diffs.mean())
    # Two-sided bootstrap p-value with a +1 correction.
    if observed >= 0:
        tail = float(np.mean(means <= 0.0))
    else:
        tail = float(np.mean(means >= 0.0))
    p_value = min(1.0, 2.0 * tail)
    p_value = max(p_value, 1.0 / (n_boot + 1))
    return lo, hi, p_value


def cohens_dz(differences: Sequence[float]) -> float:
    diffs = np.asarray(list(differences), dtype=np.float64)
    if diffs.size < 2:
        return 0.0
    std = float(diffs.std(ddof=1))
    if std == 0.0:
        return 0.0 if float(diffs.mean()) == 0.0 else float(np.sign(diffs.mean()) * np.inf)
    return float(diffs.mean() / std)


def holm_bonferroni(p_values: Sequence[float]) -> list[float]:
    m = len(p_values)
    order = sorted(range(m), key=lambda i: p_values[i])
    adjusted = [0.0] * m
    running = 0.0
    for rank, idx in enumerate(order):
        factor = m - rank
        value = min(1.0, factor * float(p_values[idx]))
        running = max(running, value)
        adjusted[idx] = running
    return adjusted


def compare_arms(
    treatment_records: Sequence[dict],
    control_records: Sequence[dict],
    treatment: str,
    control: str,
    metric: str = "id_exact",
    n_boot: int = 2000,
    seed: int = 0,
) -> PairedComparison:
    seed_t, seed_c, seed_diffs = seed_grouped_differences(
        treatment_records, control_records, metric
    )
    _, _, task_diffs, _ = paired_task_differences(treatment_records, control_records, metric)
    lo, hi, p_value = paired_bootstrap_ci(seed_diffs, n_boot=n_boot, seed=seed)
    std = float(seed_diffs.std(ddof=1)) if seed_diffs.size > 1 else 0.0
    return PairedComparison(
        treatment=treatment,
        control=control,
        metric=metric,
        n_seeds=int(seed_diffs.size),
        n_tasks=int(task_diffs.size),
        mean_difference=float(seed_diffs.mean()),
        std_difference=std,
        ci95_low=lo,
        ci95_high=hi,
        p_value=p_value,
        p_holm=p_value,
        cohens_dz=cohens_dz(seed_diffs),
        treatment_mean=float(seed_t.mean()),
        control_mean=float(seed_c.mean()),
    )


def primary_paired_analysis(
    records_by_arm: dict[str, Sequence[dict]],
    metric: str = "id_exact",
    n_boot: int = 2000,
    seed: int = 0,
    comparisons: Iterable[tuple[str, str]] = PRIMARY_COMPARISONS,
) -> list[PairedComparison]:
    raw: list[PairedComparison] = []
    for i, (treatment, control) in enumerate(comparisons):
        raw.append(
            compare_arms(
                records_by_arm[treatment],
                records_by_arm[control],
                treatment=treatment,
                control=control,
                metric=metric,
                n_boot=n_boot,
                seed=seed + i,
            )
        )
    adjusted = holm_bonferroni([row.p_value for row in raw])
    out: list[PairedComparison] = []
    for row, p_holm in zip(raw, adjusted):
        out.append(
            PairedComparison(
                treatment=row.treatment,
                control=row.control,
                metric=row.metric,
                n_seeds=row.n_seeds,
                n_tasks=row.n_tasks,
                mean_difference=row.mean_difference,
                std_difference=row.std_difference,
                ci95_low=row.ci95_low,
                ci95_high=row.ci95_high,
                p_value=row.p_value,
                p_holm=float(p_holm),
                cohens_dz=row.cohens_dz,
                treatment_mean=row.treatment_mean,
                control_mean=row.control_mean,
            )
        )
    return out


def seed_means(records: Sequence[dict], metric: str) -> np.ndarray:
    by_seed: dict[int, list[float]] = {}
    for rec in records:
        by_seed.setdefault(int(rec["seed"]), []).append(_as_float_metric(rec, metric))
    return np.asarray([float(np.mean(by_seed[s])) for s in sorted(by_seed)], dtype=np.float64)


def mean_sd_ci(values: Sequence[float], n_boot: int = 2000, seed: int = 0) -> dict[str, float]:
    arr = np.asarray(list(values), dtype=np.float64)
    if arr.size == 0:
        return {"mean": 0.0, "sd": 0.0, "ci95_low": 0.0, "ci95_high": 0.0, "n": 0}
    mean = float(arr.mean())
    sd = float(arr.std(ddof=1)) if arr.size > 1 else 0.0
    if arr.size == 1:
        return {"mean": mean, "sd": 0.0, "ci95_low": mean, "ci95_high": mean, "n": 1}
    lo, hi, _ = paired_bootstrap_ci(arr, n_boot=n_boot, seed=seed)
    return {"mean": mean, "sd": sd, "ci95_low": lo, "ci95_high": hi, "n": int(arr.size)}


def arm_metric_summary(
    records: Sequence[dict],
    metric: str = "id_exact",
    n_boot: int = 2000,
    seed: int = 0,
) -> dict[str, float]:
    return mean_sd_ci(seed_means(records, metric), n_boot=n_boot, seed=seed)


def filter_records(records: Sequence[dict], **equals: object) -> list[dict]:
    out = []
    for rec in records:
        if all(rec.get(key) == value for key, value in equals.items()):
            out.append(rec)
    return out


def breakdown_summaries(
    records: Sequence[dict],
    field: str,
    metric: str = "id_exact",
    n_boot: int = 2000,
    seed: int = 0,
) -> dict[str, dict[str, float]]:
    values = sorted({rec.get(field) for rec in records}, key=lambda x: (str(type(x)), x))
    summary = {}
    for i, value in enumerate(values):
        subset = [rec for rec in records if rec.get(field) == value]
        summary[str(value)] = arm_metric_summary(subset, metric=metric, n_boot=n_boot, seed=seed + i)
        summary[str(value)]["n_tasks"] = len(subset)
    return summary


def accuracy_at_candidate_budget(records: Sequence[dict], budget: int, metric: str = "id_exact") -> float:
    """Exact for arms that stop at the first support solution and do not grow a library.

    A task solved at candidate count k remains solved at every budget >= k.
    Unsolved tasks at the recorded run budget stay unsolved at smaller budgets.
    """
    if not records:
        return 0.0
    hits = 0
    for rec in records:
        solved = bool(rec.get("support_exact")) and int(rec.get("candidate_evaluations") or 0) <= int(budget)
        if metric == "id_exact":
            hits += int(solved and bool(rec.get("id_exact")))
        elif metric == "ood_exact":
            hits += int(solved and bool(rec.get("ood_exact")))
        else:
            hits += int(solved and bool(rec.get(metric)))
    return float(hits / len(records))


def summarize_resources(resources_by_arm: dict[str, dict]) -> dict[str, dict]:
    keys = (
        "wall_ms",
        "cpu_ms",
        "peak_rss_bytes",
        "primitive_ops",
        "neural_evals",
        "candidate_evaluations",
    )
    summary = {}
    for arm, payload in resources_by_arm.items():
        summary[arm] = {key: payload.get(key) for key in keys}
    return summary
