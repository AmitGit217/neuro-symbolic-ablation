"""Phase 4 freeze helpers, encoding limits, and figure writers."""

from __future__ import annotations

from pathlib import Path

from evaluation.statistics import accuracy_at_candidate_budget, arm_metric_summary, breakdown_summaries
from experiments.phase4 import load_phase4_config, slim_record
from neural.encoding import LMAX_OUT, encode_value
from reports.plots import render_all


def test_phase4_job_guard_is_dsl_scoped():
    from benchmark.generators.family import FamilyGenerationConfig, generate_family_split
    from evaluation.leakage import LeakageGuard

    lists = generate_family_split(
        "evaluation",
        0,
        FamilyGenerationConfig(dsl="lists", n_tasks=2, max_depth=2, counts_by_depth=((1, 1), (2, 1))),
    )
    fsm = generate_family_split(
        "evaluation",
        0,
        FamilyGenerationConfig(dsl="fsm", n_tasks=2, max_depth=2, counts_by_depth=((1, 1), (2, 1))),
    )
    guard = LeakageGuard()
    guard.register_final_eval([task for task in lists + fsm if task.dsl == "lists"])
    guard.assert_examples_allowed(fsm[0].validation, context="phase4.fsm.validation")


def test_phase4_config_is_frozen_and_matches_dataset_hash():
    cfg = load_phase4_config()
    assert cfg["candidate_evaluations"] == 2000
    assert cfg["max_program_length"] == 8
    assert cfg["dataset_hash"] == "4e7e9da4a009a3345498b907d7963dc6d1561e63ba974d37ffa8f831398ec7b1"
    assert cfg["evaluation_seeds"] == list(range(20))
    assert "PHASE4" in cfg["label"]


def test_grid_encoding_fits_neural_output_budget():
    grid = tuple(tuple(range(8)) for _ in range(8))
    encoded = encode_value(grid, "grids")
    assert len(encoded) == 67
    assert len(encoded) <= LMAX_OUT


def test_accuracy_at_budget_uses_recorded_solution_cost():
    records = [
        {"seed": 0, "support_exact": True, "id_exact": True, "ood_exact": True, "candidate_evaluations": 150},
        {"seed": 0, "support_exact": True, "id_exact": False, "ood_exact": False, "candidate_evaluations": 800},
        {"seed": 0, "support_exact": False, "id_exact": False, "ood_exact": False, "candidate_evaluations": 2000},
    ]
    assert accuracy_at_candidate_budget(records, 200) == 1 / 3
    assert accuracy_at_candidate_budget(records, 1000) == 1 / 3
    assert accuracy_at_candidate_budget(records, 100) == 0.0


def test_breakdown_and_arm_summary_group_by_seed():
    records = [
        {"seed": 0, "dsl": "lists", "id_exact": True},
        {"seed": 0, "dsl": "grids", "id_exact": False},
        {"seed": 1, "dsl": "lists", "id_exact": True},
        {"seed": 1, "dsl": "grids", "id_exact": True},
    ]
    summary = arm_metric_summary(records, "id_exact", n_boot=100, seed=0)
    assert summary["n"] == 2
    by_dsl = breakdown_summaries(records, "dsl", "id_exact", n_boot=100, seed=0)
    assert by_dsl["lists"]["mean"] == 1.0
    assert by_dsl["grids"]["n_tasks"] == 2


def test_slim_record_drops_event_traces():
    slim = slim_record({"task_id": "t", "arm": "A0", "seed": 0, "events": [{"x": 1}], "id_exact": True})
    assert "events" not in slim
    assert slim["task_id"] == "t"


def test_plots_write_eight_figures(tmp_path: Path):
    stats = {
        "arm_summaries": {
            arm: {
                "id_exact": {"mean": 0.5, "ci95_low": 0.4, "ci95_high": 0.6},
                "ood_exact": {"mean": 0.4, "ci95_low": 0.3, "ci95_high": 0.5},
            }
            for arm in ("A0", "A1", "A2", "A3", "A4", "A5", "A6", "A7", "A8")
        },
        "breakdowns": {
            arm: {
                "depth": {str(d): {"mean": 0.5} for d in range(1, 9)},
                "dsl": {dsl: {"mean": 0.5} for dsl in ("lists", "arithmetic", "strings", "grids", "fsm")},
            }
            for arm in ("A0", "A1", "A3", "A5", "A6", "A7")
        },
        "condition_breakdown": {
            name: {
                arm: {"id_exact": {"mean": 0.4}}
                for arm in ("A1", "A3", "A6", "A7")
            }
            for name in (
                "standard_iid",
                "unseen_compositions",
                "no_idioms",
                "high_idiom_reuse",
                "longer_inputs",
                "larger_values",
                "cross_dsl",
            )
        },
        "budget_curves": {
            "truncation": {"A0": [{"budget": 200, "id_exact": 0.2}, {"budget": 2000, "id_exact": 0.4}]},
            "reruns": {"A3": [{"budget": 200, "id_exact": 0.3}, {"budget": 2000, "id_exact": 0.5}]},
        },
        "resources": {arm: {"wall_ms": 1000.0} for arm in ("A0", "A1", "A2", "A3", "A4", "A5", "A6", "A7", "A8")},
        "library": {
            "A2": {"library_trace": [{"wave": 1, "n_macros": 1, "macros_used": 2}]},
            "A5": {"guide_trace": [{"stage": "after_wave_1", "next_symbol_accuracy": 0.4}]},
            "A6": {"guide_trace": [{"stage": "daydream_after_wave_1", "next_symbol_accuracy": 0.5}]},
        },
        "ablation_summaries": {
            "A6_random": {"id_exact": {"mean": 0.5}},
            "A6_difficulty_controlled": {"id_exact": {"mean": 0.5}},
        },
        "primary_comparisons_id": [
            {
                "treatment": "A1",
                "control": "A0",
                "mean_difference": 0.1,
                "ci95_low": 0.05,
                "ci95_high": 0.15,
            }
        ],
    }
    stats_path = tmp_path / "statistics.json"
    stats_path.write_text(__import__("json").dumps(stats), encoding="utf-8")
    paths = render_all(stats_path, tmp_path / "figures")
    assert len(paths) == 8
    assert all(path.exists() and path.stat().st_size > 0 for path in paths)
