"""Tiny multi-DSL smoke: all nine arms run on every family without type errors."""

from __future__ import annotations

from arms.base import PRIMARY_ARMS
from benchmark.dsl import FAMILY_NAMES
from benchmark.generators.family import FamilyGenerationConfig, generate_family_split
from evaluation.leakage import LeakageGuard
from experiments.runner import run_arm
from search.best_first import GuidanceWeights


TINY = {
    "candidate_evaluations": 20,
    "max_program_length": 3,
    "neural_epochs": 1,
    "neural_lr": 0.003,
    "guide_epochs": 1,
    "guide_lr": 0.003,
    "daydream_programs": 2,
}


def _slice(dsl: str, split: str, seed: int, forbidden: set):
    return generate_family_split(
        split,
        seed,
        FamilyGenerationConfig(
            dsl=dsl,
            n_tasks=2,
            max_depth=2,
            counts_by_depth=((1, 1), (2, 1)),
        ),
        global_forbidden_inputs=forbidden,
    )


def test_all_arms_run_on_all_five_dsls():
    for dsl in FAMILY_NAMES:
        forbidden: set = set()
        meta = _slice(dsl, "meta_train", 200, forbidden)
        dev = _slice(dsl, "development", 100, forbidden)
        guard = LeakageGuard()
        guard.register_final_eval(list(meta) + list(dev))
        for arm in PRIMARY_ARMS:
            result = run_arm(
                arm,
                dev,
                meta,
                seed=100,
                pilot_cfg=TINY,
                guidance_weights=GuidanceWeights(),
                guard=guard,
            )
            assert result.records
            assert len(result.records) == len(dev)
            assert all(rec["arm"] == arm for rec in result.records)
            assert guard.events == []
