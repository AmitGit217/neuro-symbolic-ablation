#!/usr/bin/env python3
"""Tiny end-to-end smoke check for Phase 1 arms A0, A1, A2, A3, A4, A8."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from benchmark.generator import config_from_mapping, generate_split
from benchmark.splits import SPLIT_DEVELOPMENT, SPLIT_META_TRAIN
from configs.loader import load_benchmark_config, load_smoke_config
from evaluation.leakage import LeakageGuard
from evaluation.metadata import collect_metadata
from evaluation.metrics import summarize_records
from evaluation.resources import ResourceMonitor
from evaluation.runner import run_symbolic_arm
from neural.arm_08_memorization_control import run_a8_diagnostic
from neural.transducer import run_a4
from search.scoring import PartialCreditWeights
from search.search_trace import validate_trace


def main() -> int:
    bench = load_benchmark_config()
    smoke = load_smoke_config()
    gen_cfg = config_from_mapping(
        bench,
        counts_override={int(k): int(v) for k, v in smoke["counts_by_depth"].items()},
        max_depth=int(smoke["max_hidden_depth"]),
    )
    meta = generate_split(SPLIT_META_TRAIN, int(smoke["meta_train_seed"]), gen_cfg)
    dev = generate_split(SPLIT_DEVELOPMENT, int(smoke["development_seed"]), gen_cfg)
    guard = LeakageGuard()
    guard.register_final_eval(meta + dev)

    out_dir = ROOT / "outputs" / "smoke"
    out_dir.mkdir(parents=True, exist_ok=True)
    monitor = ResourceMonitor()
    monitor.start()

    weights = PartialCreditWeights()
    budget = int(smoke["candidate_evaluations"])
    max_len = int(smoke["max_program_length"])
    summary = {}

    arm_kwargs = {
        "A0": dict(arm_id="A0", use_library=False, deduplicate=False),
        "A1": dict(arm_id="A1", use_library=False, deduplicate=False),
        "A2": dict(
            arm_id="A2",
            use_library=True,
            require_validation=True,
            deduplicate=False,
        ),
        "A3": dict(
            arm_id="A3",
            use_library=True,
            require_validation=True,
            deduplicate=True,
            behavioral_dedup=True,
        ),
    }
    for arm, kwargs in arm_kwargs.items():
        records, library = run_symbolic_arm(
            tasks=dev,
            budget=budget,
            max_program_length=max_len,
            weights=weights,
            guard=guard,
            **kwargs,
        )
        for rec in records:
            validate_trace(rec)
            (out_dir / f"{arm}_{rec['task_id'].replace(':', '_')}.json").write_text(
                json.dumps(rec, indent=2, sort_keys=True), encoding="utf-8"
            )
        summary[arm] = {
            "metrics": summarize_records(records),
            "n_macros": len(library.macros),
            "library_version": library.version,
        }

    a4 = run_a4(
        meta_train_tasks=meta,
        eval_tasks=dev,
        epochs=int(smoke["neural_epochs"]),
        lr=float(smoke["neural_lr"]),
        seed=int(smoke["development_seed"]),
        guard=guard,
    )
    for rec in a4.records:
        validate_trace(rec)
    summary["A4"] = {
        "metrics": summarize_records(a4.records),
        "architecture": a4.architecture,
        "train_compute": a4.train_compute,
        "inference_compute": a4.inference_compute,
    }

    a8 = run_a8_diagnostic(
        tasks=dev,
        epochs=int(smoke["a8_epochs"]),
        lr=float(smoke["neural_lr"]),
        seed=int(smoke["development_seed"]),
        guard=guard,
    )
    for rec in a8.records:
        validate_trace(rec)
    summary["A8"] = {
        "metrics": summarize_records(a8.records),
        "architecture": a8.architecture,
        "note": a8.note,
        "diagnostic_only": True,
    }

    resources = monitor.stop()
    payload = {
        "summary": summary,
        "resources": resources.__dict__,
        "metadata": collect_metadata(
            ROOT,
            {"benchmark": bench, "smoke": smoke},
            dataset_hash="smoke",
        ),
        "n_meta_train": len(meta),
        "n_dev": len(dev),
    }
    (out_dir / "summary.json").write_text(
        json.dumps(payload, indent=2, sort_keys=True, default=str), encoding="utf-8"
    )
    print(json.dumps(summary, indent=2, default=str))
    print("smoke traces written to", out_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
