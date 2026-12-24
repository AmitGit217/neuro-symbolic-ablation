"""Tune A5 guidance weights on development seeds 100-104 only."""

from __future__ import annotations

from typing import Any, Sequence

from arms.arm_05_guidance import run_arm as run_a5
from arms.base import ArmContext
from benchmark.generator import GenerationConfig, generate_split
from benchmark.splits import SPLIT_DEVELOPMENT, SPLIT_META_TRAIN
from evaluation.leakage import LeakageGuard
from evaluation.metrics import summarize_records
from search.best_first import GuidanceWeights
from search.scoring import PartialCreditWeights

GUIDANCE_GRID = (
    GuidanceWeights(partial_credit=1.0, complexity=0.2, guidance=0.0),
    GuidanceWeights(partial_credit=1.0, complexity=0.2, guidance=0.15),
    GuidanceWeights(partial_credit=1.0, complexity=0.2, guidance=0.25),
    GuidanceWeights(partial_credit=1.0, complexity=0.2, guidance=0.40),
    GuidanceWeights(partial_credit=1.0, complexity=0.1, guidance=0.25),
    GuidanceWeights(partial_credit=1.0, complexity=0.3, guidance=0.25),
)


def tune_guidance_weights(
    gen_cfg: GenerationConfig,
    development_seeds: Sequence[int],
    meta_train_seed: int,
    budget: int,
    max_program_length: int,
    neural_epochs: int,
    guide_epochs: int,
) -> dict[str, Any]:
    allowed = {100, 101, 102, 103, 104}
    if set(int(s) for s in development_seeds) - allowed:
        raise ValueError("guidance tuning may use development seeds 100-104 only")
    forbidden: set[tuple[int, ...]] = set()
    meta = generate_split(
        SPLIT_META_TRAIN, meta_train_seed, gen_cfg, global_forbidden_inputs=forbidden
    )
    development: list = []
    for seed in development_seeds:
        development.extend(
            generate_split(
                SPLIT_DEVELOPMENT, seed, gen_cfg, global_forbidden_inputs=forbidden
            )
        )
    guard = LeakageGuard()
    guard.register_final_eval(list(meta) + list(development))

    trials = []
    best = None
    best_score = -1.0
    for weights in GUIDANCE_GRID:
        records = []
        for seed in development_seeds:
            tasks = [t for t in development if t.seed == seed]
            ctx = ArmContext(
                tasks=tasks,
                meta_train=meta,
                budget=budget,
                max_program_length=max_program_length,
                seed=seed,
                weights=PartialCreditWeights(),
                guidance_weights=weights,
                neural_epochs=neural_epochs,
                guide_epochs=guide_epochs,
                guard=guard,
            )
            result = run_a5(ctx)
            records.extend(result.records)
        metrics = summarize_records(records)
        score = float(metrics.get("id_exact_rate") or 0.0)
        ood = float(metrics.get("ood_exact_rate") or 0.0)
        evals = float(metrics.get("candidate_evaluations_mean") or 0.0)
        trial = {
            "weights": {
                "partial_credit": weights.partial_credit,
                "complexity": weights.complexity,
                "guidance": weights.guidance,
            },
            "id_exact_rate": score,
            "ood_exact_rate": ood,
            "candidate_evaluations_mean": evals,
            "metrics": metrics,
        }
        trials.append(trial)
        better = False
        if best is None or score > best_score:
            better = True
        elif score == best_score:
            best_ood = float(best.get("ood_exact_rate") or 0.0)
            best_evals = float(best.get("candidate_evaluations_mean") or 0.0)
            if ood > best_ood or (ood == best_ood and evals < best_evals):
                better = True
        if better:
            best_score = score
            best = trial
    return {
        "tuned_on": "development",
        "development_seeds": list(development_seeds),
        "trials": trials,
        "selected": best,
        "frozen": True,
    }
