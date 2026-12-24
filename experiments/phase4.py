"""Frozen Phase 4 full evaluation with per-seed checkpoints and multiprocessing."""

from __future__ import annotations

import csv
import gzip
import json
import os
import pickle
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import replace
from pathlib import Path
from typing import Any, Sequence

from arms.arm_02_macros import run_support_only
from arms.arm_03_dedup import run_dedup_behavioral, run_dedup_none, run_dedup_syntactic
from arms.arm_06_daydreaming import run_control
from arms.base import ArmContext, PRIMARY_ARMS
from arms import ARM_RUNNERS
from benchmark.dataset_builder import (
    _family_config,
    build_phase3_dataset,
    hash_tasks,
    load_phase3_config,
)
from benchmark.dsl import FAMILY_NAMES
from benchmark.generators.family import FamilyGenerationConfig, generate_family_split
from benchmark.splits import ALL_CONDITIONS, SPLIT_EVALUATION, STANDARD_IID
from benchmark.types import Task
from configs.loader import load_yaml
from evaluation.leakage import LeakageGuard
from evaluation.metadata import collect_metadata, hash_jsonable
from evaluation.metrics import summarize_records
from evaluation.statistics import (
    PRIMARY_COMPARISONS,
    accuracy_at_candidate_budget,
    arm_metric_summary,
    breakdown_summaries,
    compare_arms,
    holm_bonferroni,
    primary_paired_analysis,
    summarize_resources,
)
from neural.daydreaming import DAYDREAM_CONTROLS
from search.best_first import GuidanceWeights
from search.scoring import PartialCreditWeights

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT = ROOT / "outputs" / "phase4_full"
SLIM_KEYS = (
    "task_id",
    "arm",
    "seed",
    "dsl",
    "depth",
    "condition",
    "contains_idiom",
    "wave",
    "candidate_evaluations",
    "unique_states",
    "duplicates_removed",
    "selected_program",
    "support_exact",
    "validation_exact",
    "id_exact",
    "ood_exact",
    "elapsed_ms",
    "primitive_ops",
    "neural_evals",
    "id_example_exact",
    "ood_example_exact",
)


def load_phase4_config(path: str | Path | None = None) -> dict[str, Any]:
    return load_yaml(path or (ROOT / "configs" / "phase4_full.yaml"))


def load_guidance_weights() -> GuidanceWeights:
    data = load_yaml(ROOT / "configs" / "guidance.yaml")
    weights = GuidanceWeights(
        partial_credit=float(data["partial_credit_weight"]),
        complexity=float(data["complexity_weight"]),
        guidance=float(data["guidance_weight"]),
    )
    weights.validate()
    return weights


def _rewrite_condition_ids(tasks: Sequence[Task], condition: str) -> list[Task]:
    out = []
    for task in tasks:
        out.append(
            replace(
                task,
                task_id=f"evaluation:{condition}:{task.dsl}:{task.seed}:{task.index:04d}",
                condition=condition,
            )
        )
    return out


def build_condition_tasks(bundle, cfg: dict[str, Any]) -> dict[str, list[Task]]:
    phase3 = bundle.config
    dsls = list(cfg.get("dsls") or FAMILY_NAMES)
    n_tasks = int(cfg["condition_tasks_per_dsl_per_seed"])
    seeds = list(cfg["evaluation_seeds"])
    forbidden_by_dsl = {dsl: set() for dsl in dsls}
    for task in list(bundle.meta_train) + list(bundle.development) + list(bundle.validation) + list(
        bundle.evaluation
    ):
        for ex in task.all_examples():
            forbidden_by_dsl[task.dsl].add(ex.fingerprint()[0])
    condition_tasks: dict[str, list[Task]] = {STANDARD_IID: list(bundle.evaluation)}
    for condition in ALL_CONDITIONS:
        if condition == STANDARD_IID:
            continue
        bucket: list[Task] = []
        for dsl in dsls:
            local_forbidden = set(forbidden_by_dsl[dsl])
            for seed in seeds:
                family_cfg = _family_config(phase3, dsl, n_tasks, condition)
                if condition == "cross_dsl":
                    source = dsls[(dsls.index(dsl) + 1) % len(dsls)]
                    family_cfg = FamilyGenerationConfig(
                        dsl=dsl,
                        condition=condition,
                        max_depth=family_cfg.max_depth,
                        n_tasks=n_tasks,
                        counts_by_depth=family_cfg.counts_by_depth,
                        source_dsl=source,
                    )
                generated = generate_family_split(
                    SPLIT_EVALUATION,
                    int(seed),
                    family_cfg,
                    global_forbidden_inputs=local_forbidden,
                    used_signatures=set(),
                )
                bucket.extend(_rewrite_condition_ids(generated, condition))
        condition_tasks[condition] = bucket
    return condition_tasks


def slim_record(record: dict[str, Any]) -> dict[str, Any]:
    return {key: record.get(key) for key in SLIM_KEYS if key in record or key in SLIM_KEYS}


def _checkpoint_path(out: Path, arm: str, seed: int, dsl: str, tag: str = "iid") -> Path:
    return out / "checkpoints" / tag / arm / f"seed{seed:02d}_{dsl}.json"


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True, default=str), encoding="utf-8")


def _run_named_arm(arm_id: str, ctx: ArmContext):
    if arm_id in ARM_RUNNERS:
        return ARM_RUNNERS[arm_id](ctx)
    if arm_id == "A2_support_only":
        return run_support_only(ctx)
    if arm_id == "A2_validated":
        return ARM_RUNNERS["A2"](ctx)
    if arm_id == "A3_dedup_none":
        return run_dedup_none(ctx)
    if arm_id == "A3_dedup_syntactic":
        return run_dedup_syntactic(ctx)
    if arm_id == "A3_dedup_behavioral":
        return run_dedup_behavioral(ctx)
    if arm_id.startswith("A6_") or arm_id == "A5_no_daydream":
        mode = "none" if arm_id == "A5_no_daydream" else arm_id.split("A6_", 1)[1]
        return run_control(ctx, mode)
    raise KeyError(arm_id)


def _worker_init() -> None:
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    try:
        import torch

        torch.set_num_threads(1)
    except Exception:
        pass


def run_job(payload: dict[str, Any]) -> dict[str, Any]:
    """Run one (arm, seed, dsl) job. Deterministic given the frozen task slice."""
    _worker_init()
    tasks: list[Task] = payload["tasks"]
    meta: list[Task] = payload["meta_train"]
    dsl = payload["dsl"]
    guard = LeakageGuard()
    # Register only this DSL. Shared value types across families would otherwise
    # create false leakage hits (for example lists vs fsm integer sequences).
    scoped = [
        task
        for task in list(meta) + list(tasks) + list(payload.get("guard_tasks") or [])
        if task.dsl == dsl
    ]
    guard.register_final_eval(scoped)
    ctx = ArmContext(
        tasks=tasks,
        meta_train=meta,
        budget=int(payload["budget"]),
        max_program_length=int(payload["max_program_length"]),
        seed=int(payload["seed"]),
        weights=PartialCreditWeights(),
        guidance_weights=GuidanceWeights(
            partial_credit=float(payload["guidance"]["partial_credit"]),
            complexity=float(payload["guidance"]["complexity"]),
            guidance=float(payload["guidance"]["guidance"]),
        ),
        neural_epochs=int(payload["neural_epochs"]),
        neural_lr=float(payload["neural_lr"]),
        guide_epochs=int(payload["guide_epochs"]),
        guide_lr=float(payload["guide_lr"]),
        daydream_programs=int(payload["daydream_programs"]),
        guard=guard,
    )
    t0 = time.perf_counter()
    result = _run_named_arm(payload["arm"], ctx)
    elapsed = time.perf_counter() - t0
    extras = {
        "n_macros": result.extras.get("n_macros"),
        "library_hash": result.extras.get("library_hash"),
        "library_trace": result.extras.get("library_trace"),
        "guide_trace": result.extras.get("guide_trace"),
        "macros_used_tasks": result.extras.get("macros_used_tasks"),
        "metrics": result.extras.get("metrics") or summarize_records(result.records),
        "daydream_modes": [
            batch.get("mode") if isinstance(batch, dict) else getattr(batch, "mode", None)
            for batch in (result.extras.get("daydream") or [])
        ],
        "n_abstractions": len(result.extras.get("abstractions") or []),
        "role": result.extras.get("role"),
    }
    return {
        "arm": payload["arm"],
        "seed": payload["seed"],
        "dsl": payload["dsl"],
        "tag": payload["tag"],
        "budget": payload["budget"],
        "records": [slim_record(rec) for rec in result.records],
        "resources": result.resources,
        "extras": extras,
        "elapsed_s": elapsed,
        "n_tasks": len(result.records),
    }


def _jobs_for(
    arms: Sequence[str],
    seeds: Sequence[int],
    dsls: Sequence[str],
    tasks: Sequence[Task],
    meta_train: Sequence[Task],
    cfg: dict[str, Any],
    guidance: GuidanceWeights,
    tag: str,
    budget: int,
    guard_tasks: Sequence[Task],
) -> list[dict[str, Any]]:
    jobs = []
    for arm in arms:
        for seed in seeds:
            for dsl in dsls:
                slice_tasks = [t for t in tasks if t.seed == int(seed) and t.dsl == dsl]
                slice_meta = [t for t in meta_train if t.dsl == dsl]
                if not slice_tasks:
                    continue
                jobs.append(
                    {
                        "arm": arm,
                        "seed": int(seed),
                        "dsl": dsl,
                        "tag": tag,
                        "budget": int(budget),
                        "tasks": slice_tasks,
                        "meta_train": slice_meta,
                        "guard_tasks": list(guard_tasks),
                        "max_program_length": int(cfg["max_program_length"]),
                        "neural_epochs": int(cfg["neural_epochs"]),
                        "neural_lr": float(cfg["neural_lr"]),
                        "guide_epochs": int(cfg["guide_epochs"]),
                        "guide_lr": float(cfg["guide_lr"]),
                        "daydream_programs": int(cfg["daydream_programs"]),
                        "guidance": {
                            "partial_credit": guidance.partial_credit,
                            "complexity": guidance.complexity,
                            "guidance": guidance.guidance,
                        },
                    }
                )
    return jobs


def execute_jobs(
    jobs: Sequence[dict[str, Any]],
    out: Path,
    workers: int,
) -> list[dict[str, Any]]:
    pending = []
    done = []
    for job in jobs:
        path = _checkpoint_path(out, job["arm"], job["seed"], job["dsl"], job["tag"])
        if path.exists():
            done.append(json.loads(path.read_text(encoding="utf-8")))
        else:
            pending.append(job)
    if not pending:
        return done
    workers = max(1, min(int(workers), os.cpu_count() or 1, len(pending)))
    if workers == 1:
        for job in pending:
            result = run_job(job)
            _write_json(_checkpoint_path(out, job["arm"], job["seed"], job["dsl"], job["tag"]), result)
            done.append(result)
        return done
    with ProcessPoolExecutor(max_workers=workers, initializer=_worker_init) as pool:
        futures = {pool.submit(run_job, job): job for job in pending}
        for fut in as_completed(futures):
            job = futures[fut]
            result = fut.result()
            _write_json(_checkpoint_path(out, job["arm"], job["seed"], job["dsl"], job["tag"]), result)
            done.append(result)
            print(
                f"checkpoint {job['tag']} {job['arm']} seed={job['seed']} dsl={job['dsl']} "
                f"n={result['n_tasks']} {result['elapsed_s']:.1f}s",
                flush=True,
            )
    return done


def _merge_arm(results: Sequence[dict[str, Any]], arm: str) -> dict[str, Any]:
    records = []
    resources = {
        "wall_ms": 0.0,
        "cpu_ms": 0.0,
        "peak_rss_bytes": 0,
        "primitive_ops": 0,
        "neural_evals": 0,
        "candidate_evaluations": 0,
    }
    extras = {"library_trace": [], "guide_trace": [], "per_slice": []}
    for row in results:
        if row["arm"] != arm:
            continue
        records.extend(row["records"])
        res = row.get("resources") or {}
        for key in resources:
            if key == "peak_rss_bytes":
                resources[key] = max(int(resources[key]), int(res.get(key) or 0))
            else:
                resources[key] = resources[key] + (res.get(key) or 0)
        extras["per_slice"].append(
            {
                "seed": row["seed"],
                "dsl": row["dsl"],
                "n_macros": (row.get("extras") or {}).get("n_macros"),
                "library_trace": (row.get("extras") or {}).get("library_trace"),
                "guide_trace": (row.get("extras") or {}).get("guide_trace"),
                "macros_used_tasks": (row.get("extras") or {}).get("macros_used_tasks"),
            }
        )
        extras["library_trace"].extend((row.get("extras") or {}).get("library_trace") or [])
        extras["guide_trace"].extend((row.get("extras") or {}).get("guide_trace") or [])
    records.sort(key=lambda rec: (int(rec["seed"]), str(rec.get("dsl")), str(rec["task_id"])))
    return {
        "arm": arm,
        "records": records,
        "resources": resources,
        "metrics": summarize_records(records),
        "extras": extras,
    }


def _write_csv(path: Path, rows: Sequence[dict[str, Any]], fieldnames: Sequence[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(fieldnames))
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key) for key in fieldnames})


def analyze_phase4(
    records_by_arm: dict[str, list[dict]],
    resources_by_arm: dict[str, dict],
    cfg: dict[str, Any],
    extras_by_arm: dict[str, Any] | None = None,
    ablation_records: dict[str, list[dict]] | None = None,
    condition_records: dict[str, dict[str, list[dict]]] | None = None,
    budget_curves: dict[str, Any] | None = None,
) -> dict[str, Any]:
    n_boot = int(cfg["bootstrap_samples"])
    seed = int(cfg["bootstrap_seed"])
    primary = primary_paired_analysis(
        records_by_arm,
        metric="id_exact",
        n_boot=n_boot,
        seed=seed,
        comparisons=PRIMARY_COMPARISONS,
    )
    ood_primary = primary_paired_analysis(
        records_by_arm,
        metric="ood_exact",
        n_boot=n_boot,
        seed=seed + 17,
        comparisons=PRIMARY_COMPARISONS,
    )
    extra_pairs = []
    if "A4" in records_by_arm and "A3" in records_by_arm:
        extra_pairs.append(compare_arms(records_by_arm["A4"], records_by_arm["A3"], "A4", "A3", n_boot=n_boot, seed=seed + 31))
        extra_pairs.append(compare_arms(records_by_arm["A4"], records_by_arm["A0"], "A4", "A0", n_boot=n_boot, seed=seed + 32))
    if "A6" in records_by_arm and "A3" in records_by_arm:
        extra_pairs.append(compare_arms(records_by_arm["A6"], records_by_arm["A3"], "A6", "A3", n_boot=n_boot, seed=seed + 33))
    if "A7" in records_by_arm and "A2" in records_by_arm:
        extra_pairs.append(compare_arms(records_by_arm["A7"], records_by_arm["A2"], "A7", "A2", n_boot=n_boot, seed=seed + 34))
    if extra_pairs:
        adjusted = holm_bonferroni([row.p_value for row in extra_pairs])
        extra_dicts = []
        for row, p_holm in zip(extra_pairs, adjusted):
            item = row.to_dict()
            item["p_holm"] = float(p_holm)
            extra_dicts.append(item)
    else:
        extra_dicts = []

    arm_summaries = {}
    breakdowns = {}
    for arm, records in records_by_arm.items():
        arm_summaries[arm] = {
            "id_exact": arm_metric_summary(records, "id_exact", n_boot=n_boot, seed=seed),
            "ood_exact": arm_metric_summary(records, "ood_exact", n_boot=n_boot, seed=seed + 1),
            "support_exact": arm_metric_summary(records, "support_exact", n_boot=n_boot, seed=seed + 2),
            "n_tasks": len(records),
            "candidate_evaluations_mean": summarize_records(records).get("candidate_evaluations_mean"),
        }
        breakdowns[arm] = {
            "dsl": breakdown_summaries(records, "dsl", "id_exact", n_boot=n_boot, seed=seed),
            "depth": breakdown_summaries(records, "depth", "id_exact", n_boot=n_boot, seed=seed),
            "dsl_ood": breakdown_summaries(records, "dsl", "ood_exact", n_boot=n_boot, seed=seed),
            "depth_ood": breakdown_summaries(records, "depth", "ood_exact", n_boot=n_boot, seed=seed),
        }

    condition_breakdown = {}
    if condition_records:
        for condition, by_arm in condition_records.items():
            condition_breakdown[condition] = {}
            for arm, records in by_arm.items():
                condition_breakdown[condition][arm] = {
                    "id_exact": arm_metric_summary(records, "id_exact", n_boot=n_boot, seed=seed),
                    "ood_exact": arm_metric_summary(records, "ood_exact", n_boot=n_boot, seed=seed + 1),
                    "n_tasks": len(records),
                }

    ablation_summaries = {}
    if ablation_records:
        for name, records in ablation_records.items():
            ablation_summaries[name] = {
                "id_exact": arm_metric_summary(records, "id_exact", n_boot=n_boot, seed=seed),
                "ood_exact": arm_metric_summary(records, "ood_exact", n_boot=n_boot, seed=seed + 1),
                "metrics": summarize_records(records),
                "n_tasks": len(records),
            }

    truncation_curves = {}
    for arm in ("A0", "A1"):
        if arm not in records_by_arm:
            continue
        truncation_curves[arm] = []
        for budget in cfg["budget_curve"]:
            truncation_curves[arm].append(
                {
                    "budget": int(budget),
                    "id_exact": accuracy_at_candidate_budget(records_by_arm[arm], int(budget), "id_exact"),
                    "ood_exact": accuracy_at_candidate_budget(records_by_arm[arm], int(budget), "ood_exact"),
                    "method": "trace_truncation",
                }
            )

    return {
        "label": cfg["label"],
        "n_boot": n_boot,
        "primary_comparisons_id": [row.to_dict() for row in primary],
        "primary_comparisons_ood": [row.to_dict() for row in ood_primary],
        "additional_comparisons": extra_dicts,
        "arm_summaries": arm_summaries,
        "breakdowns": breakdowns,
        "condition_breakdown": condition_breakdown,
        "ablation_summaries": ablation_summaries,
        "resources": summarize_resources(resources_by_arm),
        "budget_curves": {
            "truncation": truncation_curves,
            "reruns": budget_curves or {},
        },
        "library": extras_by_arm or {},
        "notes": {
            "A4": "Support-conditioned neural baseline.",
            "A8": "Task-id memorization diagnostic; not a few-shot baseline.",
            "grouping": "Paired differences are grouped by seed on identical task instances.",
        },
    }


def run_phase4(
    output_dir: str | Path | None = None,
    workers: int | None = None,
    seeds: Sequence[int] | None = None,
    arms: Sequence[str] | None = None,
    include_ablations: bool = True,
    include_conditions: bool = True,
    include_budget_curves: bool = True,
    tag_prefix: str = "iid",
) -> dict[str, Any]:
    cfg = load_phase4_config()
    out = Path(output_dir or DEFAULT_OUT)
    out.mkdir(parents=True, exist_ok=True)
    (out / "checkpoints").mkdir(parents=True, exist_ok=True)

    print("building frozen Phase 3 dataset...", flush=True)
    bundle = build_phase3_dataset(include_conditions=False)
    if bundle.dataset_hash != cfg["dataset_hash"]:
        raise RuntimeError(
            f"dataset hash mismatch: got {bundle.dataset_hash}, expected {cfg['dataset_hash']}"
        )
    cache_path = out / "dataset_cache.pkl"
    condition_tasks = build_condition_tasks(bundle, cfg) if include_conditions else {STANDARD_IID: bundle.evaluation}
    cache_path.write_bytes(
        pickle.dumps(
            {
                "meta_train": bundle.meta_train,
                "evaluation": bundle.evaluation,
                "condition_tasks": condition_tasks,
                "dataset_hash": bundle.dataset_hash,
            }
        )
    )

    guidance = load_guidance_weights()
    eval_seeds = list(seeds if seeds is not None else cfg["evaluation_seeds"])
    dsls = list(cfg["dsls"])
    primary_arms = list(arms if arms is not None else cfg["primary_arms"])
    n_workers = int(workers if workers is not None else cfg.get("workers") or (os.cpu_count() or 1))
    eval_tasks = [t for t in bundle.evaluation if t.seed in set(eval_seeds)]
    guard_tasks = list(bundle.evaluation)

    jobs = _jobs_for(
        primary_arms,
        eval_seeds,
        dsls,
        eval_tasks,
        bundle.meta_train,
        cfg,
        guidance,
        tag_prefix,
        int(cfg["candidate_evaluations"]),
        guard_tasks,
    )
    print(f"running {len(jobs)} primary jobs with {n_workers} workers", flush=True)
    primary_results = execute_jobs(jobs, out, n_workers)

    ablation_arms = []
    if include_ablations:
        ablation_arms = [
            "A2_support_only",
            "A3_dedup_none",
            "A3_dedup_syntactic",
            "A6_random",
            "A6_difficulty_controlled",
        ]
        ablation_jobs = _jobs_for(
            ablation_arms,
            eval_seeds,
            dsls,
            eval_tasks,
            bundle.meta_train,
            cfg,
            guidance,
            "ablation",
            int(cfg["candidate_evaluations"]),
            guard_tasks,
        )
        print(f"running {len(ablation_jobs)} ablation jobs", flush=True)
        ablation_results = execute_jobs(ablation_jobs, out, n_workers)
    else:
        ablation_results = []

    condition_results = []
    if include_conditions:
        cond_arms = list(cfg["condition_arms"])
        for condition, tasks in condition_tasks.items():
            if condition == STANDARD_IID:
                continue
            slice_tasks = [t for t in tasks if t.seed in set(eval_seeds)]
            cond_jobs = _jobs_for(
                cond_arms,
                eval_seeds,
                dsls,
                slice_tasks,
                bundle.meta_train,
                cfg,
                guidance,
                f"cond_{condition}",
                int(cfg["candidate_evaluations"]),
                guard_tasks + slice_tasks,
            )
            print(f"running {len(cond_jobs)} jobs for condition {condition}", flush=True)
            condition_results.extend(execute_jobs(cond_jobs, out, n_workers))

    budget_results = []
    if include_budget_curves:
        curve_seeds = [s for s in cfg["budget_curve_rerun_seeds"] if s in set(eval_seeds)]
        curve_tasks = [t for t in bundle.evaluation if t.seed in set(curve_seeds)]
        for budget in cfg["budget_curve"]:
            if int(budget) == int(cfg["candidate_evaluations"]):
                continue
            curve_jobs = _jobs_for(
                cfg["budget_curve_rerun_arms"],
                curve_seeds,
                dsls,
                curve_tasks,
                bundle.meta_train,
                cfg,
                guidance,
                f"budget_{budget}",
                int(budget),
                guard_tasks,
            )
            print(f"running {len(curve_jobs)} budget-curve jobs at {budget}", flush=True)
            budget_results.extend(execute_jobs(curve_jobs, out, n_workers))

    records_by_arm = {}
    resources_by_arm = {}
    extras_by_arm = {}
    for arm in primary_arms:
        merged = _merge_arm(primary_results, arm)
        records_by_arm[arm] = merged["records"]
        resources_by_arm[arm] = merged["resources"]
        extras_by_arm[arm] = merged["extras"]
        gz_path = out / f"{arm}_records.json.gz"
        with gzip.open(gz_path, "wt", encoding="utf-8") as handle:
            json.dump(merged["records"], handle, sort_keys=True, default=str)

    ablation_records = {}
    for arm in ablation_arms:
        merged = _merge_arm(ablation_results, arm)
        ablation_records[arm] = merged["records"]
        with gzip.open(out / f"{arm}_records.json.gz", "wt", encoding="utf-8") as handle:
            json.dump(merged["records"], handle, sort_keys=True, default=str)
    # Named aliases required by the spec.
    if "A2" in records_by_arm:
        ablation_records["A2_validated"] = records_by_arm["A2"]
    if "A3" in records_by_arm:
        ablation_records["A3_dedup_behavioral"] = records_by_arm["A3"]
    if "A5" in records_by_arm:
        ablation_records["A5_no_daydream"] = records_by_arm["A5"]
    if "A6" in records_by_arm:
        ablation_records["A6_library"] = records_by_arm["A6"]

    condition_records: dict[str, dict[str, list[dict]]] = {STANDARD_IID: records_by_arm}
    if include_conditions:
        for condition in ALL_CONDITIONS:
            if condition == STANDARD_IID:
                continue
            condition_records[condition] = {}
            tagged = [row for row in condition_results if row["tag"] == f"cond_{condition}"]
            for arm in cfg["condition_arms"]:
                condition_records[condition][arm] = _merge_arm(tagged, arm)["records"]

    budget_curves: dict[str, list[dict[str, Any]]] = {}
    if include_budget_curves:
        curve_seeds = set(cfg["budget_curve_rerun_seeds"])
        for arm in cfg["budget_curve_rerun_arms"]:
            budget_curves[arm] = []
            for budget in cfg["budget_curve"]:
                if int(budget) == int(cfg["candidate_evaluations"]):
                    recs = [r for r in records_by_arm.get(arm, []) if int(r["seed"]) in curve_seeds]
                    method = "full_budget_subset"
                else:
                    tagged = [
                        row
                        for row in budget_results
                        if row["arm"] == arm and int(row["budget"]) == int(budget)
                    ]
                    recs = _merge_arm(tagged, arm)["records"]
                    method = "rerun"
                metrics = summarize_records(recs)
                budget_curves[arm].append(
                    {
                        "budget": int(budget),
                        "id_exact": metrics.get("id_exact_rate"),
                        "ood_exact": metrics.get("ood_exact_rate"),
                        "candidate_evaluations_mean": metrics.get("candidate_evaluations_mean"),
                        "n_tasks": metrics.get("n_tasks"),
                        "method": method,
                    }
                )

    stats = analyze_phase4(
        records_by_arm,
        resources_by_arm,
        cfg,
        extras_by_arm=extras_by_arm,
        ablation_records=ablation_records,
        condition_records=condition_records,
        budget_curves=budget_curves,
    )
    _write_json(out / "statistics.json", stats)

    metric_rows = []
    for arm, summary in stats["arm_summaries"].items():
        metric_rows.append(
            {
                "arm": arm,
                "n_tasks": summary["n_tasks"],
                "id_exact_mean": summary["id_exact"]["mean"],
                "id_exact_sd": summary["id_exact"]["sd"],
                "id_ci95_low": summary["id_exact"]["ci95_low"],
                "id_ci95_high": summary["id_exact"]["ci95_high"],
                "ood_exact_mean": summary["ood_exact"]["mean"],
                "ood_exact_sd": summary["ood_exact"]["sd"],
                "ood_ci95_low": summary["ood_exact"]["ci95_low"],
                "ood_ci95_high": summary["ood_exact"]["ci95_high"],
                "candidate_evaluations_mean": summary["candidate_evaluations_mean"],
            }
        )
    _write_csv(
        out / "arm_metrics.csv",
        metric_rows,
        [
            "arm",
            "n_tasks",
            "id_exact_mean",
            "id_exact_sd",
            "id_ci95_low",
            "id_ci95_high",
            "ood_exact_mean",
            "ood_exact_sd",
            "ood_ci95_low",
            "ood_ci95_high",
            "candidate_evaluations_mean",
        ],
    )

    config_payload = {
        "phase4": cfg,
        "benchmark": load_phase3_config(),
        "guidance": load_yaml(ROOT / "configs" / "guidance.yaml"),
        "budgets": load_yaml(ROOT / "configs" / "budgets.yaml"),
    }
    metadata = collect_metadata(ROOT, config_payload, dataset_hash=bundle.dataset_hash)
    metadata.update(
        {
            "phase": 4,
            "label": cfg["label"],
            "evaluation_seeds": eval_seeds,
            "candidate_evaluations": int(cfg["candidate_evaluations"]),
            "max_program_length": int(cfg["max_program_length"]),
            "config_hash": hash_jsonable(config_payload),
            "n_evaluation_tasks": len(eval_tasks),
            "workers": n_workers,
            "include_ablations": include_ablations,
            "include_conditions": include_conditions,
            "include_budget_curves": include_budget_curves,
        }
    )
    _write_json(out / "metadata.json", metadata)
    summary = {
        "label": cfg["label"],
        "dataset_hash": bundle.dataset_hash,
        "arm_metrics": {arm: stats["arm_summaries"][arm] for arm in primary_arms},
        "primary_comparisons": stats["primary_comparisons_id"],
        "resources": stats["resources"],
        "ablation_summaries": stats["ablation_summaries"],
        "metadata": metadata,
    }
    _write_json(out / "summary.json", summary)
    print("wrote", out, flush=True)
    return summary
