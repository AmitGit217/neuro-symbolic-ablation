"""Unified Phase 2 runner for arms A0-A8, ablations, and the labeled pilot."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Sequence

from arms import ARM_RUNNERS
from arms.arm_02_macros import run_support_only
from arms.arm_03_dedup import run_dedup_behavioral, run_dedup_none, run_dedup_syntactic
from arms.arm_06_daydreaming import run_control
from arms.base import PRIMARY_ARMS, ArmContext, ArmResult
from benchmark.generator import config_from_mapping, generate_split, hash_tasks
from benchmark.splits import SPLIT_DEVELOPMENT, SPLIT_EVALUATION, SPLIT_META_TRAIN
from configs.loader import load_benchmark_config, load_budgets, load_yaml
from evaluation.leakage import LeakageGuard
from evaluation.metadata import collect_metadata
from evaluation.metrics import summarize_records
from evaluation.statistics import (
    PRIMARY_COMPARISONS,
    primary_paired_analysis,
    summarize_resources,
)
from experiments.tune import tune_guidance_weights
from neural.daydreaming import DAYDREAM_CONTROLS
from reports.generate_report import PILOT_BANNER, comparisons_to_dicts, write_phase2_report
from search.best_first import GuidanceWeights
from search.scoring import PartialCreditWeights

ROOT = Path(__file__).resolve().parents[1]
PILOT_LABEL = PILOT_BANNER


def load_guidance_weights(path: str | Path | None = None) -> GuidanceWeights:
    data = load_yaml(path or (ROOT / "configs" / "guidance.yaml"))
    weights = GuidanceWeights(
        partial_credit=float(data["partial_credit_weight"]),
        complexity=float(data["complexity_weight"]),
        guidance=float(data["guidance_weight"]),
    )
    weights.validate()
    return weights


def _tasks_for_seeds(
    split: str,
    seeds: Sequence[int],
    gen_cfg,
    forbidden: set[tuple[int, ...]] | None = None,
) -> list:
    tasks = []
    shared = forbidden if forbidden is not None else set()
    for seed in seeds:
        tasks.extend(
            generate_split(split, int(seed), gen_cfg, global_forbidden_inputs=shared)
        )
    return tasks


def make_context(
    tasks,
    meta_train,
    seed: int,
    pilot_cfg: dict[str, Any],
    guidance_weights: GuidanceWeights,
    guard: LeakageGuard,
) -> ArmContext:
    return ArmContext(
        tasks=tasks,
        meta_train=meta_train,
        budget=int(pilot_cfg["candidate_evaluations"]),
        max_program_length=int(pilot_cfg["max_program_length"]),
        seed=int(seed),
        weights=PartialCreditWeights(),
        guidance_weights=guidance_weights,
        neural_epochs=int(pilot_cfg["neural_epochs"]),
        neural_lr=float(pilot_cfg["neural_lr"]),
        guide_epochs=int(pilot_cfg["guide_epochs"]),
        guide_lr=float(pilot_cfg["guide_lr"]),
        daydream_programs=int(pilot_cfg["daydream_programs"]),
        guard=guard,
    )


def run_arm(
    arm_id: str,
    tasks,
    meta_train,
    seed: int,
    pilot_cfg: dict[str, Any],
    guidance_weights: GuidanceWeights | None = None,
    guard: LeakageGuard | None = None,
) -> ArmResult:
    if arm_id not in ARM_RUNNERS:
        raise KeyError(f"unknown arm {arm_id}")
    ctx = make_context(
        tasks,
        meta_train,
        seed,
        pilot_cfg,
        guidance_weights or load_guidance_weights(),
        guard or LeakageGuard(),
    )
    return ARM_RUNNERS[arm_id](ctx)


def _merge_results(arm_id: str, parts: list[ArmResult]) -> dict[str, Any]:
    records = []
    resources = {
        "wall_ms": 0.0,
        "cpu_ms": 0.0,
        "peak_rss_bytes": 0,
        "primitive_ops": 0,
        "neural_evals": 0,
        "candidate_evaluations": 0,
    }
    extras: dict[str, Any] = {"per_seed": []}
    for part in parts:
        records.extend(part.records)
        for key in resources:
            if key == "peak_rss_bytes":
                resources[key] = max(int(resources[key]), int(part.resources.get(key) or 0))
            else:
                resources[key] = resources[key] + (part.resources.get(key) or 0)
        extras["per_seed"].append(
            {
                "metrics": part.extras.get("metrics"),
                "n_macros": part.extras.get("n_macros"),
                "daydream": part.extras.get("daydream"),
                "abstractions": part.extras.get("abstractions"),
            }
        )
    extras["metrics"] = summarize_records(records)
    return {
        "arm_id": arm_id,
        "records": records,
        "resources": resources,
        "extras": extras,
        "metrics": extras["metrics"],
    }


def run_phase2(
    output_dir: str | Path | None = None,
    tune: bool = True,
    include_ablations: bool = True,
    include_daydream_controls: bool = True,
    arms: Sequence[str] = PRIMARY_ARMS,
) -> dict[str, Any]:
    bench = load_benchmark_config()
    budgets = load_budgets()
    pilot_cfg = load_yaml(ROOT / "configs" / "phase2_pilot.yaml")
    if "PILOT" not in str(pilot_cfg.get("label", "")):
        raise RuntimeError("phase2 pilot config must be labeled PILOT")

    gen_cfg = config_from_mapping(
        bench,
        counts_override={int(k): int(v) for k, v in pilot_cfg["counts_by_depth"].items()},
        max_depth=int(pilot_cfg["max_hidden_depth"]),
    )
    tune_cfg = config_from_mapping(
        bench,
        counts_override={int(k): int(v) for k, v in pilot_cfg["tune_counts_by_depth"].items()},
        max_depth=int(pilot_cfg["max_hidden_depth"]),
    )

    out = Path(output_dir or (ROOT / "outputs" / "phase2_pilot"))
    out.mkdir(parents=True, exist_ok=True)

    tuning = None
    if tune:
        tuning = tune_guidance_weights(
            tune_cfg,
            development_seeds=list(pilot_cfg["development_seeds"]),
            meta_train_seed=int(pilot_cfg["meta_train_seeds"][0]),
            budget=int(pilot_cfg["tune_candidate_evaluations"]),
            max_program_length=int(pilot_cfg["max_program_length"]),
            neural_epochs=int(pilot_cfg["neural_epochs"]),
            guide_epochs=int(pilot_cfg["guide_epochs"]),
        )
        selected = tuning["selected"]["weights"]
        frozen = {
            "schema_version": 1,
            "frozen": True,
            "tuned_on": "development",
            "development_seeds": list(pilot_cfg["development_seeds"]),
            "partial_credit_weight": selected["partial_credit"],
            "complexity_weight": selected["complexity"],
            "guidance_weight": selected["guidance"],
            "depth_penalty_equivalent": selected["complexity"],
            "selection_id_exact_rate": tuning["selected"]["id_exact_rate"],
            "selection_rule": "max_id_exact_then_ood_then_fewer_candidate_evaluations",
        }
        (ROOT / "configs" / "guidance.yaml").write_text(
            _dump_yaml(frozen), encoding="utf-8"
        )
        (out / "tuning.json").write_text(
            json.dumps(tuning, indent=2, sort_keys=True, default=str), encoding="utf-8"
        )

    guidance_weights = load_guidance_weights()
    forbidden: set[tuple[int, ...]] = set()
    meta_train = _tasks_for_seeds(
        SPLIT_META_TRAIN, pilot_cfg["meta_train_seeds"], gen_cfg, forbidden
    )
    eval_by_seed = {
        int(seed): generate_split(
            SPLIT_EVALUATION, int(seed), gen_cfg, global_forbidden_inputs=forbidden
        )
        for seed in pilot_cfg["evaluation_seeds"]
    }
    all_eval = [task for seed in pilot_cfg["evaluation_seeds"] for task in eval_by_seed[int(seed)]]
    guard = LeakageGuard()
    guard.register_final_eval(list(meta_train) + all_eval)

    arm_payloads: dict[str, dict[str, Any]] = {}
    records_by_arm: dict[str, list[dict]] = {}
    resources_by_arm: dict[str, dict] = {}
    for arm_id in arms:
        parts = []
        for seed in pilot_cfg["evaluation_seeds"]:
            result = run_arm(
                arm_id,
                eval_by_seed[int(seed)],
                meta_train,
                int(seed),
                pilot_cfg,
                guidance_weights=guidance_weights,
                guard=guard,
            )
            parts.append(result)
        merged = _merge_results(arm_id, parts)
        arm_payloads[arm_id] = merged
        records_by_arm[arm_id] = merged["records"]
        resources_by_arm[arm_id] = merged["resources"]
        slim_records = []
        for rec in merged["records"]:
            item = dict(rec)
            item.pop("events", None)
            slim_records.append(item)
        (out / f"{arm_id}_records.json").write_text(
            json.dumps(slim_records, indent=2, sort_keys=True, default=str),
            encoding="utf-8",
        )

    comparisons = primary_paired_analysis(
        records_by_arm,
        metric="id_exact",
        n_boot=int(pilot_cfg["bootstrap_samples"]),
        seed=0,
        comparisons=PRIMARY_COMPARISONS,
    )

    ablation_metrics: dict[str, Any] = {}
    if include_ablations:
        ablation_runners = {
            "A2_support_only": run_support_only,
            "A2_validated": ARM_RUNNERS["A2"],
            "A3_dedup_none": run_dedup_none,
            "A3_dedup_syntactic": run_dedup_syntactic,
            "A3_dedup_behavioral": run_dedup_behavioral,
        }
        for name, fn in ablation_runners.items():
            records = []
            for seed in pilot_cfg["evaluation_seeds"]:
                ctx = make_context(
                    eval_by_seed[int(seed)],
                    meta_train,
                    int(seed),
                    pilot_cfg,
                    guidance_weights,
                    guard,
                )
                records.extend(fn(ctx).records)
            ablation_metrics[name] = summarize_records(records)

    daydream_controls: dict[str, Any] = {}
    if include_daydream_controls:
        for mode in DAYDREAM_CONTROLS:
            records = []
            traces = []
            for seed in pilot_cfg["evaluation_seeds"]:
                ctx = make_context(
                    eval_by_seed[int(seed)],
                    meta_train,
                    int(seed),
                    pilot_cfg,
                    guidance_weights,
                    guard,
                )
                result = run_control(ctx, mode)
                records.extend(result.records)
                traces.extend(result.extras.get("daydream") or [])
            key = "A5_no_daydream" if mode == "none" else f"A6_{mode}"
            daydream_controls[key] = summarize_records(records)
            (out / f"{key}_daydream.json").write_text(
                json.dumps(traces, indent=2, sort_keys=True, default=str),
                encoding="utf-8",
            )

    payload = {
        "label": PILOT_LABEL,
        "phase": 2,
        "not_final_benchmark": True,
        "evaluation_seeds": list(pilot_cfg["evaluation_seeds"]),
        "development_seeds": list(pilot_cfg["development_seeds"]),
        "tasks_per_seed": sum(int(v) for v in pilot_cfg["counts_by_depth"].values()),
        "candidate_evaluations": int(pilot_cfg["candidate_evaluations"]),
        "full_budget_candidate_evaluations": int(budgets["candidate_evaluations"]),
        "guidance_weights": {
            "partial_credit": guidance_weights.partial_credit,
            "complexity": guidance_weights.complexity,
            "guidance": guidance_weights.guidance,
        },
        "arm_metrics": {arm: arm_payloads[arm]["metrics"] for arm in arms},
        "primary_comparisons": comparisons_to_dicts(comparisons),
        "resources": summarize_resources(resources_by_arm),
        "ablation_metrics": ablation_metrics,
        "daydream_controls": daydream_controls,
        "tuning": tuning,
        "dataset_hash": hash_tasks(list(meta_train) + all_eval),
        "metadata": collect_metadata(
            ROOT,
            {"benchmark": bench, "pilot": pilot_cfg, "guidance": load_yaml(ROOT / "configs" / "guidance.yaml")},
            dataset_hash=hash_tasks(list(meta_train) + all_eval),
        ),
        "note": "A4 is the neural baseline. A8 is a memorization diagnostic reported separately.",
    }
    write_phase2_report(out, payload)
    (out / "paired_comparisons.json").write_text(
        json.dumps(payload["primary_comparisons"], indent=2, sort_keys=True),
        encoding="utf-8",
    )
    return payload


def _dump_yaml(data: dict[str, Any]) -> str:
    lines = [
        "# Frozen A5/A6 guidance combination weights.",
        "# Tuned on development seeds 100-104 only. Do not retune on evaluation seeds.",
    ]
    for key, value in data.items():
        if isinstance(value, list):
            lines.append(f"{key}: [{', '.join(str(v) for v in value)}]")
        elif isinstance(value, bool):
            lines.append(f"{key}: {'true' if value else 'false'}")
        else:
            lines.append(f"{key}: {value}")
    return "\n".join(lines) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description="Run the Phase 2 PILOT (not the final benchmark).")
    parser.add_argument("--output", default=str(ROOT / "outputs" / "phase2_pilot"))
    parser.add_argument("--skip-tune", action="store_true")
    parser.add_argument("--skip-ablations", action="store_true")
    parser.add_argument("--skip-daydream-controls", action="store_true")
    args = parser.parse_args()
    payload = run_phase2(
        output_dir=args.output,
        tune=not args.skip_tune,
        include_ablations=not args.skip_ablations,
        include_daydream_controls=not args.skip_daydream_controls,
    )
    print(PILOT_LABEL)
    print(json.dumps(payload["arm_metrics"], indent=2, default=str))
    print("wrote", args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
