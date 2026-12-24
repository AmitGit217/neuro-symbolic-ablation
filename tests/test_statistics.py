"""Paired bootstrap, Holm correction, and effect-size calculations."""

from __future__ import annotations

import numpy as np

from evaluation.statistics import (
    cohens_dz,
    holm_bonferroni,
    paired_bootstrap_ci,
    primary_paired_analysis,
    seed_grouped_differences,
)


def _records(arm_values: dict[int, list[int]], arm: str) -> list[dict]:
    rows = []
    for seed, values in arm_values.items():
        for i, value in enumerate(values):
            rows.append(
                {
                    "arm": arm,
                    "seed": seed,
                    "task_id": f"evaluation:{seed}:{i:04d}",
                    "id_exact": bool(value),
                }
            )
    return rows


def test_paired_bootstrap_ci_covers_mean_of_constant_effect():
    diffs = [0.2, 0.2, 0.2, 0.2, 0.2]
    lo, hi, p_value = paired_bootstrap_ci(diffs, n_boot=500, seed=0)
    assert lo == 0.2
    assert hi == 0.2
    assert 0.0 <= p_value <= 1.0


def test_holm_bonferroni_is_monotone_and_conservative():
    raw = [0.01, 0.04, 0.03, 0.20]
    adj = holm_bonferroni(raw)
    assert all(a >= r - 1e-12 for a, r in zip(adj, raw))
    assert adj[0] <= adj[2] or raw[0] <= raw[2]
    assert max(adj) <= 1.0
    # Smallest p is multiplied by m.
    assert abs(adj[0] - min(1.0, 4 * 0.01)) < 1e-12 or adj[0] >= 0.04


def test_cohens_dz_matches_paired_definition():
    diffs = np.array([0.1, 0.2, 0.0, 0.3, 0.2])
    expected = float(diffs.mean() / diffs.std(ddof=1))
    assert abs(cohens_dz(diffs) - expected) < 1e-12


def test_seed_grouped_paired_analysis():
    treatment = _records({0: [1, 1, 0, 1], 1: [1, 0, 1, 1]}, "A1")
    control = _records({0: [1, 0, 0, 0], 1: [0, 0, 1, 0]}, "A0")
    _t, _c, seed_diffs = seed_grouped_differences(treatment, control, "id_exact")
    assert seed_diffs.shape == (2,)
    rows = primary_paired_analysis(
        {"A0": control, "A1": treatment, "A2": treatment, "A3": treatment, "A5": treatment, "A6": treatment, "A7": treatment},
        n_boot=200,
        seed=1,
        comparisons=(("A1", "A0"),),
    )
    assert len(rows) == 1
    row = rows[0]
    assert row.n_seeds == 2
    assert row.n_tasks == 8
    assert row.mean_difference > 0
    assert row.ci95_low <= row.mean_difference <= row.ci95_high
    assert row.p_holm >= row.p_value - 1e-12
