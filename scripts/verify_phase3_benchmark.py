#!/usr/bin/env python3
"""Verify the frozen Phase 3 10,000-task multi-DSL benchmark."""

from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from benchmark.dataset_builder import (  # noqa: E402
    build_phase3_dataset,
    distribution_summary,
    hash_tasks,
    load_phase3_config,
)
from benchmark.dsl import FAMILY_NAMES, get_dsl  # noqa: E402
from benchmark.generators.family import (  # noqa: E402
    FamilyGenerationConfig,
    collect_bigrams,
    generate_family_split,
    idiom_rate,
)
from benchmark.splits import (  # noqa: E402
    SPLIT_DEVELOPMENT,
    SPLIT_EVALUATION,
    SPLIT_META_TRAIN,
    SPLIT_VALIDATION,
    assert_split_isolation,
)
from benchmark.splits.conditions import (  # noqa: E402
    HIGH_IDIOM_REUSE,
    NO_IDIOMS,
    UNSEEN_COMPOSITIONS,
)


def _write_distributions(path: Path, summary: dict, cfg: dict) -> None:
    ev = summary["evaluation"]
    lines = [
        "# BENCHMARK v2 distributions (Phase 3, frozen)",
        "",
        "This document records the verified Phase 3 multi-DSL benchmark.",
        "Phase 4 nine-arm evaluation has **not** been run.",
        "",
        f"- Dataset hash: `{summary['dataset_hash']}`",
        f"- Evaluation tasks: **{summary['n_evaluation_tasks']}**",
        f"- DSL families: {', '.join(cfg['dsls'])}",
        f"- Evaluation seeds: {cfg['splits']['evaluation_seeds']}",
        f"- Tasks per DSL per evaluation seed: {cfg['generation']['tasks_per_dsl_per_seed']}",
        "",
        "## Split sizes",
        "",
        f"- Meta-train: {summary['meta_train']['n_tasks']}",
        f"- Development (seeds 100–104): {summary['development']['n_tasks']}",
        f"- Independent validation: {summary['validation']['n_tasks']}",
        f"- Evaluation: {summary['evaluation']['n_tasks']}",
        "",
        "## Evaluation counts by DSL",
        "",
        "| DSL | Tasks |",
        "|---|---:|",
    ]
    for dsl, n in ev["by_dsl"].items():
        lines.append(f"| {dsl} | {n} |")
    lines += [
        "",
        "## Evaluation counts by depth",
        "",
        "| Depth | Tasks |",
        "|---|---:|",
    ]
    for depth, n in ev["by_depth"].items():
        lines.append(f"| {depth} | {n} |")
    lines += [
        "",
        "## Evaluation counts by seed",
        "",
        "| Seed | Tasks |",
        "|---|---:|",
    ]
    for seed, n in ev["by_seed"].items():
        lines.append(f"| {seed} | {n} |")
    lines += [
        "",
        "## Condition slices",
        "",
        "The 10,000 evaluation tasks use `standard_iid`. Additional condition",
        "generators are verified on deterministic slices and tagged explicitly.",
        "",
    ]
    for name, block in summary["conditions"].items():
        lines.append(f"### `{name}`")
        lines.append("")
        lines.append(f"- Tasks: {block['n_tasks']}")
        lines.append(f"- By DSL: {block['by_dsl']}")
        lines.append(f"- By depth: {block['by_depth']}")
        lines.append(f"- Idiom rate by DSL: {block['idiom_rate_by_dsl']}")
        lines.append("")
    lines += [
        "## Leakage",
        "",
        "Task ids and example inputs are disjoint across meta-train, development,",
        "independent validation, and evaluation, for every DSL family.",
        f"Unseen-composition bigram overlap with meta-train: "
        f"{summary['unseen_bigram_overlap_with_meta_train']}.",
        "",
        "## Idiom rates on standard IID evaluation",
        "",
    ]
    for dsl, rate in ev["idiom_rate_by_dsl"].items():
        lines.append(f"- `{dsl}`: {rate:.3f}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    cfg = load_phase3_config()
    print("building Phase 3 dataset...")
    bundle = build_phase3_dataset(cfg, include_conditions=True)
    n_eval = len(bundle.evaluation)
    expected = (
        len(cfg["dsls"])
        * len(cfg["splits"]["evaluation_seeds"])
        * int(cfg["generation"]["tasks_per_dsl_per_seed"])
    )
    if n_eval != expected:
        raise SystemExit(f"expected {expected} evaluation tasks, got {n_eval}")
    if expected != 10000:
        raise SystemExit(f"Phase 3 evaluation scale must be 10000, got {expected}")

    rebuilt = build_phase3_dataset(cfg, include_conditions=False)
    if rebuilt.dataset_hash != bundle.dataset_hash:
        raise SystemExit("dataset hash is not deterministic")
    if hash_tasks(rebuilt.evaluation) != hash_tasks(bundle.evaluation):
        raise SystemExit("evaluation hash mismatch")

    assert_split_isolation(
        bundle.meta_train,
        bundle.development,
        bundle.validation,
        bundle.evaluation,
        names=(SPLIT_META_TRAIN, SPLIT_DEVELOPMENT, SPLIT_VALIDATION, SPLIT_EVALUATION),
    )

    by_dsl = Counter(t.dsl for t in bundle.evaluation)
    if set(by_dsl) != set(FAMILY_NAMES):
        raise SystemExit(f"evaluation missing DSL families: {by_dsl}")
    if any(n != 2000 for n in by_dsl.values()):
        raise SystemExit(f"each DSL must contribute 2000 eval tasks, got {by_dsl}")

    by_depth = Counter(t.depth for t in bundle.evaluation)
    if set(by_depth) != set(range(1, 9)):
        raise SystemExit(f"evaluation missing depths: {sorted(by_depth)}")
    if max(by_depth.values()) - min(by_depth.values()) > 250:
        raise SystemExit(f"depth distribution is unbalanced: {by_depth}")

    # Condition checks on dedicated slices.
    for dsl in FAMILY_NAMES:
        train = [t for t in bundle.meta_train if t.dsl == dsl]
        unseen = generate_family_split(
            SPLIT_EVALUATION,
            901,
            FamilyGenerationConfig(dsl=dsl, condition=UNSEEN_COMPOSITIONS, n_tasks=8),
        )
        if collect_bigrams(train) & collect_bigrams(unseen):
            raise SystemExit(f"{dsl}: unseen compositions overlap meta-train bigrams")
        no = generate_family_split(
            SPLIT_EVALUATION,
            902,
            FamilyGenerationConfig(dsl=dsl, condition=NO_IDIOMS, n_tasks=16),
        )
        high = generate_family_split(
            SPLIT_EVALUATION,
            902,
            FamilyGenerationConfig(dsl=dsl, condition=HIGH_IDIOM_REUSE, n_tasks=16),
        )
        if idiom_rate(high) <= idiom_rate(no):
            raise SystemExit(f"{dsl}: high_idiom_reuse is not richer than no_idioms")
        get_dsl(dsl)

    summary = distribution_summary(bundle)
    docs = ROOT / "docs" / "BENCHMARK-v2-DISTRIBUTIONS.md"
    _write_distributions(docs, summary, cfg)
    out = ROOT / "outputs" / "phase3_verify"
    out.mkdir(parents=True, exist_ok=True)
    (out / "summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True, default=str), encoding="utf-8"
    )
    print(json.dumps({"dataset_hash": bundle.dataset_hash, "n_evaluation": n_eval}, indent=2))
    print("wrote", docs)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
