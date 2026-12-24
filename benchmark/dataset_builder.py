"""Scalable Phase 3 dataset builder for five DSLs, four splits, and 20 eval seeds."""

from __future__ import annotations

import hashlib
import json
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

from benchmark.dsl import FAMILY_NAMES, get_dsl
from benchmark.generators.family import (
    FamilyGenerationConfig,
    balanced_counts,
    collect_bigrams,
    generate_family_split,
    held_out_bigrams,
    idiom_rate,
)
from benchmark.splits import (
    ALL_CONDITIONS,
    SPLIT_DEVELOPMENT,
    SPLIT_EVALUATION,
    SPLIT_META_TRAIN,
    SPLIT_VALIDATION,
    STANDARD_IID,
    UNSEEN_COMPOSITIONS,
    assert_split_isolation,
)
from benchmark.types import Task
from configs.loader import load_yaml

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = ROOT / "configs" / "benchmark_v2_full.yaml"


def hash_tasks(tasks: Sequence[Task]) -> str:
    payload = [task.to_canonical_dict() for task in tasks]
    blob = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()


@dataclass
class Phase3Bundle:
    meta_train: list[Task]
    development: list[Task]
    validation: list[Task]
    evaluation: list[Task]
    dataset_hash: str
    config: dict[str, Any]
    condition_tasks: dict[str, list[Task]] = field(default_factory=dict)

    def all_tasks(self) -> list[Task]:
        extra = [task for group in self.condition_tasks.values() for task in group]
        return (
            list(self.meta_train)
            + list(self.development)
            + list(self.validation)
            + list(self.evaluation)
            + extra
        )


def load_phase3_config(path: str | Path | None = None) -> dict[str, Any]:
    return load_yaml(path or DEFAULT_CONFIG)


def _counts_tuple(raw: dict[str, Any] | None, n_tasks: int, max_depth: int) -> tuple[tuple[int, int], ...]:
    if raw:
        return tuple(sorted((int(k), int(v)) for k, v in raw.items()))
    counts = balanced_counts(n_tasks, max_depth)
    return tuple(sorted(counts.items()))


def _family_config(
    cfg: dict[str, Any],
    dsl: str,
    n_tasks: int,
    condition: str,
    counts_override: dict[int, int] | None = None,
) -> FamilyGenerationConfig:
    gen = cfg["generation"]
    max_depth = int(gen["max_hidden_depth"])
    if counts_override is not None:
        counts = tuple(sorted((int(k), int(v)) for k, v in counts_override.items()))
    elif n_tasks == int(gen["tasks_per_dsl_per_seed"]) and sum(
        int(v) for v in (gen.get("counts_by_depth") or {}).values()
    ) == n_tasks:
        counts = _counts_tuple(gen.get("counts_by_depth"), n_tasks, max_depth)
    else:
        counts = tuple(sorted(balanced_counts(n_tasks, max_depth).items()))
    return FamilyGenerationConfig(
        dsl=dsl,
        condition=condition,
        max_depth=max_depth,
        n_tasks=n_tasks,
        n_support=int(gen["n_support"]),
        n_validation=int(gen["n_validation"]),
        n_id_test=int(gen["n_id_test"]),
        n_ood_test=int(gen["n_ood_test"]),
        counts_by_depth=counts,
    )


def _generate_split_family(
    split: str,
    seeds: Sequence[int],
    dsls: Sequence[str],
    cfg: dict[str, Any],
    n_tasks: int,
    condition: str,
    forbidden_by_dsl: dict[str, set],
    signatures_by_dsl: dict[str, set],
) -> list[Task]:
    tasks: list[Task] = []
    for dsl in dsls:
        for seed in seeds:
            family_cfg = _family_config(cfg, dsl, n_tasks, condition)
            tasks.extend(
                generate_family_split(
                    split,
                    int(seed),
                    family_cfg,
                    global_forbidden_inputs=forbidden_by_dsl[dsl],
                    used_signatures=set(),
                )
            )
    return tasks


def build_phase3_dataset(
    config: dict[str, Any] | None = None,
    include_conditions: bool = True,
    evaluation_seeds: Sequence[int] | None = None,
    tasks_per_dsl_per_seed: int | None = None,
) -> Phase3Bundle:
    cfg = config or load_phase3_config()
    dsls = list(cfg.get("dsls") or FAMILY_NAMES)
    splits = cfg["splits"]
    gen = cfg["generation"]
    eval_seeds = list(evaluation_seeds if evaluation_seeds is not None else splits["evaluation_seeds"])
    n_eval = int(
        tasks_per_dsl_per_seed
        if tasks_per_dsl_per_seed is not None
        else gen["tasks_per_dsl_per_seed"]
    )
    forbidden_by_dsl = {dsl: set() for dsl in dsls}
    signatures_by_dsl = {dsl: set() for dsl in dsls}

    meta_train = _generate_split_family(
        SPLIT_META_TRAIN,
        splits["meta_train_seeds"],
        dsls,
        cfg,
        int(splits["meta_train_tasks_per_dsl_per_seed"]),
        STANDARD_IID,
        forbidden_by_dsl,
        signatures_by_dsl,
    )
    development = _generate_split_family(
        SPLIT_DEVELOPMENT,
        splits["development_seeds"],
        dsls,
        cfg,
        int(splits["development_tasks_per_dsl_per_seed"]),
        STANDARD_IID,
        forbidden_by_dsl,
        signatures_by_dsl,
    )
    validation = _generate_split_family(
        SPLIT_VALIDATION,
        splits["validation_seeds"],
        dsls,
        cfg,
        int(splits["validation_tasks_per_dsl_per_seed"]),
        STANDARD_IID,
        forbidden_by_dsl,
        signatures_by_dsl,
    )
    evaluation = _generate_split_family(
        SPLIT_EVALUATION,
        eval_seeds,
        dsls,
        cfg,
        n_eval,
        STANDARD_IID,
        forbidden_by_dsl,
        signatures_by_dsl,
    )
    assert_split_isolation(
        meta_train,
        development,
        validation,
        evaluation,
        names=(SPLIT_META_TRAIN, SPLIT_DEVELOPMENT, SPLIT_VALIDATION, SPLIT_EVALUATION),
    )

    condition_tasks: dict[str, list[Task]] = {}
    if include_conditions:
        # Tiny deterministic condition slices for documentation and tests.
        # Full Phase 4 condition sweeps reuse the same generators.
        tiny = 8
        for condition in ALL_CONDITIONS:
            if condition == STANDARD_IID:
                continue
            bucket: list[Task] = []
            cond_forbidden = {dsl: set(forbidden_by_dsl[dsl]) for dsl in dsls}
            cond_sigs = {dsl: set() for dsl in dsls}
            target_dsls = dsls
            for dsl in target_dsls:
                family_cfg = _family_config(cfg, dsl, tiny, condition)
                if condition == "cross_dsl":
                    source = dsls[(dsls.index(dsl) + 1) % len(dsls)]
                    family_cfg = FamilyGenerationConfig(
                        dsl=dsl,
                        condition=condition,
                        max_depth=family_cfg.max_depth,
                        n_tasks=tiny,
                        counts_by_depth=family_cfg.counts_by_depth,
                        source_dsl=source,
                    )
                bucket.extend(
                    generate_family_split(
                        SPLIT_EVALUATION,
                        900 + dsls.index(dsl),
                        family_cfg,
                        global_forbidden_inputs=cond_forbidden[dsl],
                        used_signatures=set(),
                    )
                )
            condition_tasks[condition] = bucket

    digest = hash_tasks(meta_train + development + validation + evaluation)
    return Phase3Bundle(
        meta_train=meta_train,
        development=development,
        validation=validation,
        evaluation=evaluation,
        dataset_hash=digest,
        config=cfg,
        condition_tasks=condition_tasks,
    )


def distribution_summary(bundle: Phase3Bundle) -> dict[str, Any]:
    def _summarize(tasks: Sequence[Task]) -> dict[str, Any]:
        by_dsl = Counter(t.dsl for t in tasks)
        by_depth = Counter(t.depth for t in tasks)
        by_condition = Counter(t.condition for t in tasks)
        by_seed = Counter(t.seed for t in tasks)
        idiom = {
            dsl: idiom_rate([t for t in tasks if t.dsl == dsl])
            for dsl in sorted(by_dsl)
        }
        return {
            "n_tasks": len(tasks),
            "by_dsl": dict(sorted(by_dsl.items())),
            "by_depth": {str(k): by_depth[k] for k in sorted(by_depth)},
            "by_condition": dict(sorted(by_condition.items())),
            "by_seed": {str(k): by_seed[k] for k in sorted(by_seed)},
            "idiom_rate_by_dsl": idiom,
        }

    held = {
        dsl: sorted([list(pair) for pair in held_out_bigrams(get_dsl(dsl))])[:12]
        for dsl in (bundle.config.get("dsls") or FAMILY_NAMES)
    }
    unseen = bundle.condition_tasks.get(UNSEEN_COMPOSITIONS, [])
    overlap = 0
    for dsl in bundle.config.get("dsls") or FAMILY_NAMES:
        train_bigrams = collect_bigrams([t for t in bundle.meta_train if t.dsl == dsl])
        unseen_bigrams = collect_bigrams([t for t in unseen if t.dsl == dsl])
        overlap += len(train_bigrams & unseen_bigrams)
    return {
        "dataset_hash": bundle.dataset_hash,
        "meta_train": _summarize(bundle.meta_train),
        "development": _summarize(bundle.development),
        "validation": _summarize(bundle.validation),
        "evaluation": _summarize(bundle.evaluation),
        "conditions": {
            name: _summarize(tasks) for name, tasks in sorted(bundle.condition_tasks.items())
        },
        "held_out_bigram_preview": held,
        "unseen_bigram_overlap_with_meta_train": overlap,
        "n_evaluation_tasks": len(bundle.evaluation),
    }
