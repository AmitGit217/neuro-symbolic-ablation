"""Shared Phase 2 execution engine. Every arm sees the same tasks, support, and budgets."""

from __future__ import annotations

import random
from typing import Any, Sequence

import numpy as np
import torch

from arms.base import ArmContext, ArmResult
from benchmark.types import Task, TaskPublicView
from evaluation.metrics import summarize_records
from evaluation.resources import ResourceMonitor
from evaluation.runner import _finalize_trace
from experiments.waves import WAVES, split_waves
from library.library import Library
from library.macro_extraction import compress_library
from library.macro_validation import CandidateProgram, validate_candidate
from library.versioning import hash_library
from neural.abstraction_model import AbstractionLog, discover_abstractions
from neural.arm_08_memorization_control import run_a8_diagnostic
from neural.daydreaming import (
    DaydreamGenerationParams,
    DaydreamLog,
    generate_daydream_batch,
    update_guide_with_daydreams,
)
from neural.guidance import NeuralGuide, samples_from_verified_programs, train_guide
from neural.transducer import run_a4
from search.best_first import search_best_first
from search.bfs import search_bfs
from search.deduplication import Deduper


def _guide_probe(guide: NeuralGuide, samples) -> float | None:
    """Next-symbol accuracy on verified support-only samples. Does not use eval outputs."""
    if guide is None or not samples or not guide.trained:
        return None
    saved = int(guide.neural_evals)
    correct = 0
    total = 0
    names = list(guide.symbol_index)
    for sample in samples:
        for i, symbol in enumerate(sample.program):
            scores = {
                name: guide.score_expansion(sample.support, sample.program[:i], name)
                for name in names
            }
            pred = max(scores, key=scores.get)
            correct += int(pred == symbol)
            total += 1
    guide.neural_evals = saved
    if total == 0:
        return None
    return float(correct / total)


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def _search_one(
    arm_id: str,
    library: Library,
    view: TaskPublicView,
    ctx: ArmContext,
    *,
    use_bfs: bool,
    deduplicate: bool,
    syntactic: bool,
    behavioral: bool,
    guidance: NeuralGuide | None,
) -> tuple[tuple[int, ...] | None, SearchTrace]:
    deduper = None
    if deduplicate:
        deduper = Deduper(library=library, syntactic=syntactic, behavioral=behavioral)
    if use_bfs:
        return search_bfs(
            library,
            view,
            budget=ctx.budget,
            max_program_length=ctx.max_program_length,
            arm=arm_id,
            guard=ctx.guard,
            deduper=deduper,
        )
    return search_best_first(
        library,
        view,
        budget=ctx.budget,
        max_program_length=ctx.max_program_length,
        objective="partial_credit",
        weights=ctx.weights,
        depth_penalty=ctx.depth_penalty,
        arm=arm_id,
        guard=ctx.guard,
        deduper=deduper,
        guidance=guidance,
        guidance_weights=ctx.guidance_weights if guidance is not None else None,
    )


def _validated(
    library: Library,
    task: Task,
    program: tuple[int, ...] | None,
    require_validation: bool,
    guard,
) -> bool:
    if program is None:
        return False
    candidate = CandidateProgram(
        task_id=task.task_id,
        program=program,
        expanded=library.expand(program),
    )
    result = validate_candidate(
        library,
        candidate,
        task.public_view(),
        require_validation=require_validation,
        guard=guard,
    )
    return bool(result.accepted)


def _warmup_verified_samples(
    meta_train: Sequence[Task],
    ctx: ArmContext,
    library: Library,
) -> list:
    views: list[TaskPublicView] = []
    programs: list[tuple[str, ...] | None] = []
    flags: list[bool] = []
    for task in meta_train:
        view = task.public_view()
        program, _trace = search_best_first(
            library,
            view,
            budget=ctx.budget,
            max_program_length=ctx.max_program_length,
            objective="partial_credit",
            weights=ctx.weights,
            depth_penalty=ctx.depth_penalty,
            arm="A3_warmup",
            guard=ctx.guard,
        )
        views.append(view)
        if program is None:
            programs.append(None)
            flags.append(False)
            continue
        names = tuple(library.names[s] for s in program)
        programs.append(names)
        flags.append(_validated(library, task, program, True, ctx.guard))
    return samples_from_verified_programs(
        views,
        programs,
        flags,
        source_wave=0,
        source_split="meta_train",
        guard=ctx.guard,
    )


def run_symbolic_phase2(
    arm_id: str,
    ctx: ArmContext,
    *,
    use_bfs: bool = False,
    use_macros: bool = False,
    require_validation: bool = True,
    deduplicate: bool = False,
    syntactic_dedup: bool = True,
    behavioral_dedup: bool = False,
    use_guidance: bool = False,
    daydream_mode: str = "none",
    use_abstractions: bool = False,
) -> ArmResult:
    seed_everything(ctx.seed)
    monitor = ResourceMonitor()
    monitor.start()
    dsl_name = ctx.tasks[0].dsl if ctx.tasks else "lists"
    library = Library(dsl_name=dsl_name)
    guide = NeuralGuide() if use_guidance else None
    if guide is not None:
        guide.bind_dsl(dsl_name)
    train_log: list[dict[str, Any]] = []
    daydream_log = DaydreamLog()
    abstraction_log = AbstractionLog()
    records: list[dict] = []
    verified_all: list[CandidateProgram] = []
    views_all: dict[str, TaskPublicView] = {}
    verified_depths: list[int] = []

    if guide is not None:
        guide.sync_library(library.names, library.expansions)
        warmup = _warmup_verified_samples(ctx.meta_train, ctx, Library(dsl_name=dsl_name))
        train_report = train_guide(
            guide,
            warmup,
            epochs=ctx.guide_epochs,
            lr=ctx.guide_lr,
            seed=ctx.seed,
            library_names=library.names,
            library_expansions=library.expansions,
            guard=ctx.guard,
        )
        train_report["stage"] = "meta_train_warmup"
        train_log.append(train_report)

    waves = split_waves(ctx.tasks)
    library_trace: list[dict[str, Any]] = [
        {
            "wave": 0,
            "n_macros": len(library.macros),
            "n_symbols": len(library.names),
            "macros_used": 0,
        }
    ]
    guide_trace: list[dict[str, Any]] = []
    macros_used = 0
    for wave in WAVES:
        wave_verified: list[CandidateProgram] = []
        wave_views: list[TaskPublicView] = []
        wave_programs: list[tuple[str, ...] | None] = []
        wave_flags: list[bool] = []
        if guide is not None:
            guide.sync_library(library.names, library.expansions)
        for task in waves[wave]:
            view = task.public_view()
            views_all[task.task_id] = view
            program, trace = _search_one(
                arm_id,
                library,
                view,
                ctx,
                use_bfs=use_bfs,
                deduplicate=deduplicate,
                syntactic=syntactic_dedup,
                behavioral=behavioral_dedup,
                guidance=guide,
            )
            record = _finalize_trace(task, library, program, trace)
            record["neural_evals"] = int(getattr(trace, "neural_evals", 0))
            record["wave"] = wave
            record["dsl"] = task.dsl
            record["depth"] = task.depth
            record["condition"] = task.condition
            record["contains_idiom"] = bool(task.contains_idiom)
            record["elapsed_ms"] = float(trace.elapsed_ms)
            record["primitive_ops"] = int(trace.primitive_ops)
            if program is not None:
                expanded = library.expand(program)
                if any(len(library.expansions[s]) > 1 for s in program):
                    macros_used += 1
                record["expanded_length"] = len(expanded)
            records.append(record)
            monitor.add_candidate_evaluations(trace.candidate_evaluations)
            monitor.add_primitive_ops(trace.primitive_ops)
            monitor.add_neural_evals(int(getattr(trace, "neural_evals", 0)))
            monitor.sample()

            accepted = _validated(
                library, task, program, require_validation=True, guard=ctx.guard
            )
            names = tuple(library.names[s] for s in program) if program is not None else None
            wave_views.append(view)
            wave_programs.append(names)
            wave_flags.append(accepted)
            if program is not None:
                candidate = CandidateProgram(
                    task_id=task.task_id,
                    program=program,
                    expanded=library.expand(program),
                )
                if accepted or (use_macros and not require_validation):
                    # Library compression applies its own validation gate.
                    wave_verified.append(candidate)
                    verified_all.append(candidate)
                if accepted:
                    verified_depths.append(len(library.expand(program)))

        if use_macros and wave_verified:
            compress_library(
                library,
                wave_verified,
                views_all,
                require_validation=require_validation,
                guard=ctx.guard,
            )
        if use_abstractions and verified_all:
            report = discover_abstractions(
                library,
                verified_all,
                views_all,
                require_validation=True,
                guard=ctx.guard,
            )
            abstraction_log.record(report)
            monitor.sample()

        library_trace.append(
            {
                "wave": wave,
                "n_macros": len(library.macros),
                "n_symbols": len(library.names),
                "macros_used": macros_used,
            }
        )

        if guide is not None:
            samples = samples_from_verified_programs(
                wave_views,
                wave_programs,
                wave_flags,
                source_wave=wave,
                source_split=waves[wave][0].split if waves[wave] else "evaluation",
                guard=ctx.guard,
            )
            train_report = train_guide(
                guide,
                samples,
                epochs=ctx.guide_epochs,
                lr=ctx.guide_lr,
                seed=ctx.seed + wave,
                library_names=library.names,
                library_expansions=library.expansions,
                guard=ctx.guard,
            )
            train_report["stage"] = f"after_wave_{wave}"
            train_report["next_symbol_accuracy"] = _guide_probe(guide, samples)
            train_log.append(train_report)
            guide_trace.append(
                {
                    "stage": f"after_wave_{wave}",
                    "next_symbol_accuracy": train_report["next_symbol_accuracy"],
                    "n_samples": train_report.get("n_samples", 0),
                }
            )
            if daydream_mode != "none":
                params = DaydreamGenerationParams(
                    mode=daydream_mode,
                    n_programs=ctx.daydream_programs,
                    n_examples=4,
                    max_program_length=min(4, ctx.max_program_length),
                    seed=ctx.seed * 100 + wave,
                    source_wave=wave,
                    dsl=dsl_name,
                )
                batch = generate_daydream_batch(
                    library,
                    params,
                    verified_depths=verified_depths,
                    guard=ctx.guard,
                )
                daydream_log.record(batch)
                dream_report = update_guide_with_daydreams(
                    guide,
                    library,
                    batch,
                    epochs=max(1, ctx.guide_epochs),
                    lr=ctx.guide_lr,
                    seed=ctx.seed + 50 + wave,
                    guard=ctx.guard,
                )
                dream_report["stage"] = f"daydream_after_wave_{wave}"
                dream_report["next_symbol_accuracy"] = _guide_probe(guide, samples)
                train_log.append(dream_report)
                guide_trace.append(
                    {
                        "stage": f"daydream_after_wave_{wave}",
                        "mode": daydream_mode,
                        "next_symbol_accuracy": dream_report["next_symbol_accuracy"],
                        "n_samples": len(samples),
                    }
                )

    snapshot = monitor.stop()
    extras = {
        "metrics": summarize_records(records),
        "library_hash": hash_library(library),
        "n_macros": len(library.macros),
        "library_names": list(library.names),
        "train_log": train_log,
        "daydream": daydream_log.batches,
        "abstractions": abstraction_log.reports,
        "guide": None if guide is None else guide.architecture_report(),
        "library_trace": library_trace,
        "guide_trace": guide_trace,
        "macros_used_tasks": macros_used,
    }
    return ArmResult(
        arm_id=arm_id,
        records=records,
        resources=snapshot.__dict__,
        extras=extras,
    )


def run_a4_phase2(ctx: ArmContext) -> ArmResult:
    seed_everything(ctx.seed)
    monitor = ResourceMonitor()
    monitor.start()
    report = run_a4(
        meta_train_tasks=ctx.meta_train,
        eval_tasks=ctx.tasks,
        epochs=ctx.neural_epochs,
        lr=ctx.neural_lr,
        seed=ctx.seed,
        guard=ctx.guard,
    )
    neural_evals = int(report.inference_compute.get("neural_evals", 0))
    monitor.add_neural_evals(neural_evals)
    snapshot = monitor.stop()
    records = []
    for rec in report.records:
        rec = dict(rec)
        rec["neural_evals"] = neural_evals // max(len(report.records), 1)
        records.append(rec)
    by_id = {task.task_id: task for task in ctx.tasks}
    for rec in records:
        task = by_id.get(rec["task_id"])
        if task is not None:
            rec["dsl"] = task.dsl
            rec["depth"] = task.depth
            rec["condition"] = task.condition
            rec["contains_idiom"] = bool(task.contains_idiom)
    return ArmResult(
        arm_id="A4",
        records=records,
        resources=snapshot.__dict__,
        extras={
            "metrics": summarize_records(records),
            "architecture": report.architecture,
            "train_compute": report.train_compute,
            "inference_compute": report.inference_compute,
            "role": "neural_baseline",
        },
    )


def run_a8_phase2(ctx: ArmContext) -> ArmResult:
    seed_everything(ctx.seed)
    monitor = ResourceMonitor()
    monitor.start()
    report = run_a8_diagnostic(
        tasks=ctx.tasks,
        epochs=ctx.neural_epochs,
        lr=ctx.neural_lr,
        seed=ctx.seed,
        guard=ctx.guard,
    )
    neural_evals = sum(
        len(task.id_test) + len(task.ood_test) + len(task.support) for task in ctx.tasks
    )
    monitor.add_neural_evals(neural_evals)
    snapshot = monitor.stop()
    records = []
    by_id = {task.task_id: task for task in ctx.tasks}
    for rec in report.records:
        item = dict(rec)
        task = by_id.get(item["task_id"])
        if task is not None:
            item["dsl"] = task.dsl
            item["depth"] = task.depth
            item["condition"] = task.condition
            item["contains_idiom"] = bool(task.contains_idiom)
        records.append(item)
    return ArmResult(
        arm_id="A8",
        records=records,
        resources=snapshot.__dict__,
        extras={
            "metrics": summarize_records(report.records),
            "architecture": report.architecture,
            "train_compute": report.train_compute,
            "note": report.note,
            "diagnostic_only": True,
            "role": "memorization_diagnostic",
        },
    )
