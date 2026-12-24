"""Nine-arm deterministic runner reproducibility on a tiny task set."""

from __future__ import annotations

from arms.base import PRIMARY_ARMS
from experiments.runner import run_arm
from search.best_first import GuidanceWeights


TINY_PILOT = {
    "candidate_evaluations": 40,
    "max_program_length": 3,
    "neural_epochs": 1,
    "neural_lr": 0.003,
    "guide_epochs": 1,
    "guide_lr": 0.003,
    "daydream_programs": 3,
}


def _slim(records):
    keys = (
        "task_id",
        "arm",
        "seed",
        "selected_program",
        "candidate_evaluations",
        "support_exact",
        "id_exact",
        "ood_exact",
    )
    return [{k: rec.get(k) for k in keys} for rec in records]


def test_nine_arm_runner_is_deterministic(dev_tasks, meta_tasks, guard):
    first = {}
    second = {}
    for arm in PRIMARY_ARMS:
        r1 = run_arm(
            arm,
            dev_tasks,
            meta_tasks,
            seed=100,
            pilot_cfg=TINY_PILOT,
            guidance_weights=GuidanceWeights(),
            guard=guard,
        )
        r2 = run_arm(
            arm,
            dev_tasks,
            meta_tasks,
            seed=100,
            pilot_cfg=TINY_PILOT,
            guidance_weights=GuidanceWeights(),
            guard=guard,
        )
        first[arm] = _slim(r1.records)
        second[arm] = _slim(r2.records)
        assert first[arm] == second[arm]
        assert r1.records
        assert all(rec["seed"] == 100 for rec in r1.records)
    assert set(first) == set(PRIMARY_ARMS)


def test_all_arms_see_identical_task_ids(dev_tasks, meta_tasks, guard):
    ids = [t.task_id for t in dev_tasks]
    for arm in PRIMARY_ARMS:
        result = run_arm(
            arm,
            dev_tasks,
            meta_tasks,
            seed=100,
            pilot_cfg=TINY_PILOT,
            guard=guard,
        )
        assert [rec["task_id"] for rec in result.records] == ids
