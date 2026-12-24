"""Deterministic dataset generator with four logically separated example groups."""

from __future__ import annotations

import hashlib
import itertools
import json
import random
from collections import defaultdict
from dataclasses import dataclass
from typing import Iterable, Sequence

from benchmark.dsl import BASE_NAMES
from benchmark.interpreter import run_base
from benchmark.splits import (
    SPLIT_DEVELOPMENT,
    SPLIT_EVALUATION,
    SPLIT_META_TRAIN,
    assert_split_isolation,
    task_id_for,
)
from benchmark.types import Example, Task, freeze_list

IDIOMS: tuple[tuple[str, str], ...] = (
    ("filter_pos", "sort_asc"),
    ("reverse", "cumsum"),
    ("abs", "mul2"),
    ("filter_even", "reverse"),
    ("sort_asc", "diff"),
    ("dedup", "sort_desc"),
    ("drop_first", "cumsum"),
    ("filter_pos", "reverse"),
    ("sq", "sort_desc"),
)


@dataclass(frozen=True)
class GenerationConfig:
    max_hidden_depth: int = 4
    n_support: int = 4
    n_validation: int = 4
    n_id_test: int = 4
    n_ood_test: int = 4
    support_length: tuple[int, int] = (4, 6)
    support_value_range: int = 5
    validation_length: tuple[int, int] = (4, 6)
    validation_value_range: int = 5
    id_length: tuple[int, int] = (4, 6)
    id_value_range: int = 5
    ood_length: tuple[int, int] = (10, 14)
    ood_value_range: int = 20
    counts_by_depth: tuple[tuple[int, int], ...] = ((1, 12), (2, 20), (3, 20), (4, 20))
    idiom_enrichment: bool = True
    idiom_fraction_deep: float = 0.6
    value_cap: int = 400

    def counts(self) -> dict[int, int]:
        return {int(d): int(n) for d, n in self.counts_by_depth}


@dataclass
class DatasetBundle:
    meta_train: list[Task]
    development: list[Task]
    evaluation: list[Task]
    dataset_hash: str
    config: GenerationConfig

    def all_tasks(self) -> list[Task]:
        return list(self.meta_train) + list(self.development) + list(self.evaluation)


def make_probes() -> list[list[int]]:
    rng = random.Random(0)
    probes: list[list[int]] = []
    while len(probes) < 60:
        i = len(probes)
        length = rng.randint(4, 7) if i < 40 else rng.randint(9, 14)
        radius = 5 if i < 40 else 20
        xs = [rng.randint(-radius, radius) for _ in range(length)]
        if any(v > 0 for v in xs) and any(v < 0 for v in xs) and any(v % 2 == 0 for v in xs):
            probes.append(xs)
    return probes


PROBES = make_probes()


def signature(program: Sequence[str], value_cap: int) -> tuple[tuple[int, ...], ...] | None:
    outs: list[tuple[int, ...]] = []
    for probe in PROBES:
        y = run_base(program, list(probe))
        if len(y) == 0 or any(abs(a) > value_cap for a in y):
            return None
        outs.append(tuple(y))
    return tuple(outs)


def contains_idiom(programs: Sequence[Sequence[str]]) -> bool:
    for prog in programs:
        pairs = [(prog[i], prog[i + 1]) for i in range(len(prog) - 1)]
        if any(idiom in pairs for idiom in IDIOMS):
            return True
    return False


_UNIVERSE_CACHE: dict[tuple[int, int], dict] = {}


def build_universe(max_depth: int, value_cap: int) -> dict:
    key = (max_depth, value_cap)
    cached = _UNIVERSE_CACHE.get(key)
    if cached is not None:
        return cached
    sigs: dict[tuple, list[tuple[str, ...]]] = defaultdict(list)
    for depth in range(1, max_depth + 1):
        for prog in itertools.product(BASE_NAMES, repeat=depth):
            sig = signature(prog, value_cap)
            if sig is None:
                continue
            sigs[sig].append(prog)
    universe: dict = {}
    for sig, progs in sigs.items():
        min_depth = min(len(p) for p in progs)
        universe[sig] = {
            "min_depth": min_depth,
            "min_progs": sorted(p for p in progs if len(p) == min_depth),
        }
    _UNIVERSE_CACHE[key] = universe
    return universe


def _stable_seed(*parts: object) -> int:
    payload = "|".join(str(p) for p in parts).encode("utf-8")
    digest = hashlib.sha256(payload).hexdigest()
    return int(digest[:16], 16)


def _gen_examples(
    canon: Sequence[str],
    rng: random.Random,
    n: int,
    length_range: tuple[int, int],
    radius: int,
    forbidden_inputs: set[tuple[int, ...]],
    value_cap: int,
) -> list[Example] | None:
    out: list[Example] = []
    tries = 0
    seen = set(forbidden_inputs)
    while len(out) < n and tries < 8000:
        tries += 1
        length = rng.randint(*length_range)
        xs = [rng.randint(-radius, radius) for _ in range(length)]
        key = tuple(xs)
        if key in seen:
            continue
        ys = run_base(canon, list(xs))
        if len(ys) == 0 or any(abs(a) > value_cap for a in ys):
            continue
        seen.add(key)
        out.append(Example(freeze_list(xs), freeze_list(ys)))
    return out if len(out) == n else None


def _choose_signatures(
    rng: random.Random,
    universe: dict,
    counts: dict[int, int],
    idiom_enrichment: bool,
    idiom_fraction_deep: float,
) -> list[tuple[tuple, int]]:
    by_depth: dict[int, list] = defaultdict(list)
    for sig, info in universe.items():
        by_depth[info["min_depth"]].append(sig)
    for depth in by_depth:
        by_depth[depth].sort()

    chosen: list[tuple[tuple, int]] = []
    if counts.get(1, 0):
        depth1 = list(by_depth[1])
        rng.shuffle(depth1)
        chosen += [(sig, 1) for sig in depth1[: counts[1]]]

    if counts.get(2, 0):
        idiom_sigs = []
        for idiom in IDIOMS:
            sig = signature(idiom, 400)
            if sig in universe and universe[sig]["min_depth"] == 2:
                idiom_sigs.append(sig)
        rng.shuffle(idiom_sigs)
        if idiom_enrichment and idiom_sigs:
            n_idm = rng.randint(min(6, len(idiom_sigs)), len(idiom_sigs))
            depth2 = idiom_sigs[:n_idm]
        else:
            depth2 = []
        rest = [sig for sig in by_depth[2] if sig not in depth2]
        rng.shuffle(rest)
        depth2 += rest[: max(0, counts[2] - len(depth2))]
        chosen += [(sig, 2) for sig in depth2[: counts[2]]]

    for depth in (3, 4):
        need = counts.get(depth, 0)
        if not need:
            continue
        pool = list(by_depth[depth])
        rng.shuffle(pool)
        if idiom_enrichment:
            with_i = [sig for sig in pool if contains_idiom(universe[sig]["min_progs"])]
            without = [sig for sig in pool if not contains_idiom(universe[sig]["min_progs"])]
            k = int(round(idiom_fraction_deep * need))
            selected = with_i[:k] + without[: max(0, need - k)]
            if len(selected) < need:
                selected += [sig for sig in pool if sig not in selected][: need - len(selected)]
        else:
            selected = pool[:need]
        chosen += [(sig, depth) for sig in selected[:need]]
    return chosen


def generate_split(
    split: str,
    seed: int,
    config: GenerationConfig,
    universe: dict | None = None,
    global_forbidden_inputs: set[tuple[int, ...]] | None = None,
) -> list[Task]:
    if universe is None:
        universe = build_universe(config.max_hidden_depth, config.value_cap)
    rng = random.Random(_stable_seed("tasks", split, seed))
    chosen = _choose_signatures(
        rng,
        universe,
        config.counts(),
        config.idiom_enrichment,
        config.idiom_fraction_deep,
    )
    forbidden = set(global_forbidden_inputs or ())
    tasks: list[Task] = []
    for idx, (sig, depth) in enumerate(chosen):
        canon = universe[sig]["min_progs"][0]
        support = validation = id_test = ood_test = None
        for attempt in range(80):
            local_rng = random.Random(_stable_seed("examples", split, seed, idx, attempt))
            support = _gen_examples(
                canon,
                local_rng,
                config.n_support,
                config.support_length,
                config.support_value_range,
                forbidden,
                config.value_cap,
            )
            if support is None:
                continue
            used = forbidden | {ex.inputs for ex in support}
            validation = _gen_examples(
                canon,
                local_rng,
                config.n_validation,
                config.validation_length,
                config.validation_value_range,
                used,
                config.value_cap,
            )
            if validation is None:
                continue
            used |= {ex.inputs for ex in validation}
            id_test = _gen_examples(
                canon,
                local_rng,
                config.n_id_test,
                config.id_length,
                config.id_value_range,
                used,
                config.value_cap,
            )
            if id_test is None:
                continue
            used |= {ex.inputs for ex in id_test}
            ood_test = _gen_examples(
                canon,
                local_rng,
                config.n_ood_test,
                config.ood_length,
                config.ood_value_range,
                used,
                config.value_cap,
            )
            if ood_test is None:
                continue
            break
        if support is None or validation is None or id_test is None or ood_test is None:
            raise RuntimeError(f"failed to generate examples for {split} seed={seed} idx={idx}")
        task = Task(
            task_id=task_id_for(split, seed, idx),
            split=split,
            seed=seed,
            index=idx,
            depth=depth,
            canon=tuple(canon),
            min_progs=tuple(tuple(p) for p in universe[sig]["min_progs"]),
            contains_idiom=contains_idiom(universe[sig]["min_progs"]),
            support=tuple(support),
            validation=tuple(validation),
            id_test=tuple(id_test),
            ood_test=tuple(ood_test),
        )
        tasks.append(task)
        for ex in task.all_examples():
            forbidden.add(ex.inputs)
    if global_forbidden_inputs is not None:
        global_forbidden_inputs.update(forbidden)
    return tasks


def hash_tasks(tasks: Iterable[Task]) -> str:
    payload = [task.to_canonical_dict() for task in tasks]
    blob = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()


def generate_bundle(
    config: GenerationConfig,
    meta_train_seeds: Sequence[int],
    development_seeds: Sequence[int],
    evaluation_seeds: Sequence[int],
) -> DatasetBundle:
    universe = build_universe(config.max_hidden_depth, config.value_cap)
    forbidden: set[tuple[int, ...]] = set()
    meta_train: list[Task] = []
    development: list[Task] = []
    evaluation: list[Task] = []
    for seed in meta_train_seeds:
        meta_train.extend(
            generate_split(SPLIT_META_TRAIN, seed, config, universe, forbidden)
        )
    for seed in development_seeds:
        development.extend(
            generate_split(SPLIT_DEVELOPMENT, seed, config, universe, forbidden)
        )
    for seed in evaluation_seeds:
        evaluation.extend(
            generate_split(SPLIT_EVALUATION, seed, config, universe, forbidden)
        )
    assert_split_isolation(meta_train, development, evaluation)
    digest = hash_tasks(meta_train + development + evaluation)
    return DatasetBundle(
        meta_train=meta_train,
        development=development,
        evaluation=evaluation,
        dataset_hash=digest,
        config=config,
    )


def config_from_mapping(raw: dict, counts_override: dict | None = None, max_depth: int | None = None) -> GenerationConfig:
    gen = raw["generation"]
    counts = counts_override if counts_override is not None else gen["counts_by_depth"]
    counts_tuple = tuple(sorted((int(k), int(v)) for k, v in counts.items()))
    return GenerationConfig(
        max_hidden_depth=int(max_depth if max_depth is not None else gen["max_hidden_depth"]),
        n_support=int(gen["n_support"]),
        n_validation=int(gen["n_validation"]),
        n_id_test=int(gen["n_id_test"]),
        n_ood_test=int(gen["n_ood_test"]),
        support_length=tuple(gen["support_length"]),
        support_value_range=int(gen["support_value_range"]),
        validation_length=tuple(gen["validation_length"]),
        validation_value_range=int(gen["validation_value_range"]),
        id_length=tuple(gen["id_length"]),
        id_value_range=int(gen["id_value_range"]),
        ood_length=tuple(gen["ood_length"]),
        ood_value_range=int(gen["ood_value_range"]),
        counts_by_depth=counts_tuple,
        idiom_enrichment=bool(gen["idiom_enrichment"]),
        idiom_fraction_deep=float(gen["idiom_fraction_deep"]),
        value_cap=int(raw["dsl"]["value_cap"]),
    )
