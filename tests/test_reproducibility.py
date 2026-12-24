"""Fixed seed + frozen config produces identical outputs and hashes."""

from __future__ import annotations

from pathlib import Path

from benchmark.generator import generate_bundle, hash_tasks
from configs.loader import hash_mapping, load_arm_config, load_benchmark_config, load_budgets
from evaluation.metadata import collect_metadata
from evaluation.runner import run_symbolic_arm
from library.versioning import hash_library
from search.scoring import PartialCreditWeights


ROOT = Path(__file__).resolve().parents[1]


def test_frozen_configs_hash_stably():
    bench = load_benchmark_config()
    budgets = load_budgets()
    arm = load_arm_config("A1")
    assert hash_mapping(bench) == hash_mapping(load_benchmark_config())
    assert hash_mapping(budgets) == hash_mapping(load_budgets())
    assert arm["partial_credit"]["length_weight"] == 0.25
    assert arm["partial_credit"]["positional_weight"] == 0.40
    assert arm["partial_credit"]["jaccard_weight"] == 0.35
    assert arm["partial_credit"]["frozen"] is True


def test_dataset_hash_reproducible(tiny_config):
    a = generate_bundle(tiny_config, [200], [100], [0])
    b = generate_bundle(tiny_config, [200], [100], [0])
    assert a.dataset_hash == b.dataset_hash
    assert hash_tasks(a.all_tasks()) == hash_tasks(b.all_tasks())


def test_search_outputs_reproducible(dev_tasks, guard):
    kwargs = dict(
        arm_id="A1",
        tasks=dev_tasks,
        budget=50,
        max_program_length=3,
        weights=PartialCreditWeights(),
        guard=guard,
    )
    r1, lib1 = run_symbolic_arm(**kwargs)
    r2, lib2 = run_symbolic_arm(**kwargs)
    keys = (
        "task_id",
        "selected_program",
        "candidate_evaluations",
        "support_exact",
        "validation_exact",
        "id_exact",
        "ood_exact",
    )
    slim1 = [{k: rec[k] for k in keys} for rec in r1]
    slim2 = [{k: rec[k] for k in keys} for rec in r2]
    assert slim1 == slim2
    assert hash_library(lib1) == hash_library(lib2)


def test_metadata_contains_required_fields(tiny_config):
    bundle = generate_bundle(tiny_config, [200], [100], [0])
    meta = collect_metadata(
        ROOT,
        {"benchmark": load_benchmark_config(), "budgets": load_budgets()},
        dataset_hash=bundle.dataset_hash,
    )
    assert meta["dataset_hash"] == bundle.dataset_hash
    assert meta["config_hash"]
    assert meta["python_version"]
    assert "numpy" in meta["dependencies"]
    assert "torch" in meta["dependencies"]
    # git commit is present in this repository
    assert meta["git_commit"] is None or len(meta["git_commit"]) >= 7
