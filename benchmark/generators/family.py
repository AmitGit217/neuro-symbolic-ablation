"""Deterministic depth-1..8 task generation for every DSL family and condition."""

from __future__ import annotations

import hashlib
import random
from dataclasses import dataclass, field
from itertools import product
from typing import Any, Iterable, Sequence

from benchmark.dsl import get_dsl
from benchmark.dsl.base import DSL
from benchmark.splits import task_id_for
from benchmark.splits.conditions import (
    CROSS_DSL,
    HIGH_IDIOM_REUSE,
    LARGER_VALUES,
    LONGER_INPUTS,
    NO_IDIOMS,
    STANDARD_IID,
    UNSEEN_COMPOSITIONS,
    assert_known_condition,
)
from benchmark.types import Example, Task
from benchmark.values import freeze_value

FAMILY_LAYOUT: dict[str, dict[str, Any]] = {
    "lists": {
        "id_length": (4, 6),
        "id_value": 5,
        "ood_length": (10, 14),
        "ood_value": 20,
        "long_length": (10, 14),
        "large_value": 20,
    },
    "arithmetic": {
        "id_length": (2, 2),
        "id_value": 120,
        "ood_length": (2, 2),
        "ood_value": 200,
        "long_length": (2, 2),
        "large_value": 200,
    },
    "strings": {
        "id_length": (4, 8),
        "id_value": 5,
        "ood_length": (12, 18),
        "ood_value": 24,
        "long_length": (12, 18),
        "large_value": 24,
    },
    "grids": {
        "id_length": (3, 4),
        "id_value": 4,
        "ood_length": (5, 6),
        "ood_value": 9,
        "long_length": (5, 6),
        "large_value": 9,
    },
    "fsm": {
        "id_length": (5, 8),
        "id_value": 6,
        "ood_length": (12, 16),
        "ood_value": 14,
        "long_length": (12, 16),
        "large_value": 14,
    },
}


def balanced_counts(n_tasks: int, max_depth: int = 8) -> dict[int, int]:
    if n_tasks <= 0:
        return {d: 0 for d in range(1, max_depth + 1)}
    base = n_tasks // max_depth
    rem = n_tasks % max_depth
    counts = {}
    for i, depth in enumerate(range(1, max_depth + 1)):
        counts[depth] = base + (1 if i < rem else 0)
    return counts


def program_bigrams(program: Sequence[str]) -> set[tuple[str, str]]:
    return {(program[i], program[i + 1]) for i in range(len(program) - 1)}


def contains_idiom(program: Sequence[str], idioms: Sequence[tuple[str, str]]) -> bool:
    pairs = program_bigrams(program)
    return any(idiom in pairs for idiom in idioms)


def _stable_seed(*parts: object) -> int:
    payload = "|".join(str(p) for p in parts).encode("utf-8")
    digest = hashlib.sha256(payload).hexdigest()
    return int(digest[:16], 16)


def held_out_bigrams(dsl: DSL, fraction: float = 0.25) -> set[tuple[str, str]]:
    names = list(dsl.primitive_names)
    pairs = [(a, b) for a in names for b in names]
    rng = random.Random(_stable_seed("heldout-bigrams", dsl.name))
    rng.shuffle(pairs)
    n_hold = max(1, int(round(len(pairs) * fraction)))
    return set(pairs[:n_hold])


def training_bigrams(dsl: DSL) -> set[tuple[str, str]]:
    names = list(dsl.primitive_names)
    held = held_out_bigrams(dsl)
    return {(a, b) for a in names for b in names if (a, b) not in held}


@dataclass(frozen=True)
class FamilyGenerationConfig:
    dsl: str = "lists"
    condition: str = STANDARD_IID
    max_depth: int = 8
    n_tasks: int = 100
    n_support: int = 4
    n_validation: int = 4
    n_id_test: int = 4
    n_ood_test: int = 4
    counts_by_depth: tuple[tuple[int, int], ...] = field(default_factory=tuple)
    source_dsl: str | None = None

    def counts(self) -> dict[int, int]:
        if self.counts_by_depth:
            return {int(d): int(n) for d, n in self.counts_by_depth}
        return balanced_counts(self.n_tasks, self.max_depth)


_SHALLOW_CACHE: dict[tuple[str, int], dict[tuple, int]] = {}


def shallow_min_depth(dsl: DSL, max_depth: int = 3) -> dict[tuple, int]:
    key = (dsl.name, max_depth)
    cached = _SHALLOW_CACHE.get(key)
    if cached is not None:
        return cached
    found: dict[tuple, int] = {}
    names = dsl.primitive_names
    limit_depth = max_depth if len(names) ** min(max_depth, 3) <= 8000 else 2
    for depth in range(1, limit_depth + 1):
        for prog in product(names, repeat=depth):
            sig = dsl.signature(prog)
            if sig is None:
                continue
            previous = found.get(sig)
            if previous is None or depth < previous:
                found[sig] = depth
    _SHALLOW_CACHE[key] = found
    return found


def _sample_program(
    dsl: DSL,
    rng: random.Random,
    depth: int,
    condition: str,
    allowed_bigrams: set[tuple[str, str]] | None,
    required_bigrams: set[tuple[str, str]] | None,
) -> tuple[str, ...] | None:
    names = dsl.primitive_names
    idioms = [pair for pair in dsl.idioms if pair[0] in names and pair[1] in names]
    if condition == UNSEEN_COMPOSITIONS and depth >= 2 and allowed_bigrams:
        outgoing: dict[str, list[str]] = {}
        for a, b in allowed_bigrams:
            outgoing.setdefault(a, []).append(b)
        starts = [name for name in names if outgoing.get(name)]
        if not starts:
            return None
        prog_list = [starts[rng.randrange(len(starts))]]
        for _ in range(depth - 1):
            options = outgoing.get(prog_list[-1]) or []
            if not options:
                return None
            prog_list.append(options[rng.randrange(len(options))])
        prog = tuple(prog_list)
    elif condition == HIGH_IDIOM_REUSE and depth >= 2 and idioms:
        idiom = idioms[rng.randrange(len(idioms))]
        rest = depth - 2
        prefix_len = rng.randint(0, rest)
        prefix = tuple(names[rng.randrange(len(names))] for _ in range(prefix_len))
        suffix = tuple(names[rng.randrange(len(names))] for _ in range(rest - prefix_len))
        prog = prefix + idiom + suffix
    else:
        prog = tuple(names[rng.randrange(len(names))] for _ in range(depth))
    grams = program_bigrams(prog)
    if allowed_bigrams is not None and grams and not grams.issubset(allowed_bigrams):
        return None
    if required_bigrams is not None and depth >= 2 and grams.isdisjoint(required_bigrams):
        return None
    return prog


def _ranges_for(dsl_name: str, condition: str) -> dict[str, Any]:
    layout = FAMILY_LAYOUT[dsl_name]
    id_length = layout["id_length"]
    id_value = layout["id_value"]
    ood_length = layout["ood_length"]
    ood_value = layout["ood_value"]
    if condition == LONGER_INPUTS:
        id_length = layout["long_length"]
        ood_length = (layout["long_length"][1] + 1, layout["long_length"][1] + 4)
    if condition == LARGER_VALUES:
        id_value = layout["large_value"]
        ood_value = layout["large_value"] + max(4, layout["large_value"] // 2)
    return {
        "support_length": id_length,
        "support_value": id_value,
        "validation_length": id_length,
        "validation_value": id_value,
        "id_length": id_length,
        "id_value": id_value,
        "ood_length": ood_length,
        "ood_value": ood_value,
    }


def _gen_examples(
    dsl: DSL,
    program: Sequence[str],
    rng: random.Random,
    n: int,
    length_range: tuple[int, int],
    value_range: int,
    forbidden: set,
) -> list[Example] | None:
    out: list[Example] = []
    tries = 0
    seen = set(forbidden)
    while len(out) < n and tries < 6000:
        tries += 1
        raw = dsl.sample_input(rng, length_range, value_range)
        key = freeze_value(raw)
        if key in seen:
            continue
        try:
            ys = dsl.execute(program, raw)
        except Exception:
            continue
        if not dsl.is_acceptable_output(ys):
            continue
        seen.add(key)
        out.append(Example(dsl.freeze(raw), dsl.freeze(ys)))
    return out if len(out) == n else None


def generate_family_split(
    split: str,
    seed: int,
    config: FamilyGenerationConfig,
    global_forbidden_inputs: set | None = None,
    used_signatures: set | None = None,
) -> list[Task]:
    condition = assert_known_condition(config.condition)
    dsl = get_dsl(config.dsl)
    rng = random.Random(_stable_seed("phase3", split, config.dsl, condition, seed))
    counts = config.counts()
    forbidden = set(global_forbidden_inputs or ())
    signatures = set(used_signatures or ())
    held = held_out_bigrams(dsl)
    allowed = training_bigrams(dsl)
    shallow = shallow_min_depth(dsl, 3)
    ranges = _ranges_for(dsl.name, condition)
    tasks: list[Task] = []
    index = 0
    depths = list(range(1, config.max_depth + 1))
    if condition == UNSEEN_COMPOSITIONS:
        depths = [d for d in depths if d >= 2] or [2]
        # Rebalance requested mass onto depths >= 2.
        total = sum(counts.get(d, 0) for d in range(1, config.max_depth + 1))
        counts = balanced_counts(total, max_depth=len(depths))
        counts = {depths[i]: counts[i + 1] for i in range(len(depths))}

    for depth in depths:
        need = counts.get(depth, 0)
        made = 0
        attempts = 0
        while made < need and attempts < max(2000, need * 400):
            attempts += 1
            required = held if condition == UNSEEN_COMPOSITIONS else None
            allowed_now = held if condition == UNSEEN_COMPOSITIONS else allowed
            program = _sample_program(
                dsl, rng, depth, condition, allowed_now, required
            )
            if program is None:
                continue
            sig = dsl.signature(program)
            if sig is None or sig in signatures:
                continue
            identity = True
            for probe in dsl.probes()[:8]:
                try:
                    if dsl.freeze(dsl.execute(program, probe)) != dsl.freeze(probe):
                        identity = False
                        break
                except Exception:
                    identity = False
                    break
            if identity:
                continue
            known_depth = shallow.get(sig)
            if known_depth is not None and known_depth < depth:
                continue
            support = validation = id_test = ood_test = None
            for attempt in range(40):
                local_rng = random.Random(
                    _stable_seed("ex", split, dsl.name, condition, seed, index, attempt)
                )
                support = _gen_examples(
                    dsl,
                    program,
                    local_rng,
                    config.n_support,
                    ranges["support_length"],
                    ranges["support_value"],
                    forbidden,
                )
                if support is None:
                    continue
                used = forbidden | {freeze_value(ex.inputs) for ex in support}
                validation = _gen_examples(
                    dsl,
                    program,
                    local_rng,
                    config.n_validation,
                    ranges["validation_length"],
                    ranges["validation_value"],
                    used,
                )
                if validation is None:
                    continue
                used |= {freeze_value(ex.inputs) for ex in validation}
                id_test = _gen_examples(
                    dsl,
                    program,
                    local_rng,
                    config.n_id_test,
                    ranges["id_length"],
                    ranges["id_value"],
                    used,
                )
                if id_test is None:
                    continue
                used |= {freeze_value(ex.inputs) for ex in id_test}
                ood_test = _gen_examples(
                    dsl,
                    program,
                    local_rng,
                    config.n_ood_test,
                    ranges["ood_length"],
                    ranges["ood_value"],
                    used,
                )
                if ood_test is None:
                    continue
                break
            if support is None or validation is None or id_test is None or ood_test is None:
                continue
            task = Task(
                task_id=task_id_for(split, seed, index, dsl=dsl.name),
                split=split,
                seed=seed,
                index=index,
                depth=depth,
                canon=tuple(program),
                min_progs=(tuple(program),),
                contains_idiom=contains_idiom(program, dsl.idioms),
                support=tuple(support),
                validation=tuple(validation),
                id_test=tuple(id_test),
                ood_test=tuple(ood_test),
                dsl=dsl.name,
                condition=condition,
            )
            tasks.append(task)
            signatures.add(sig)
            for ex in task.all_examples():
                forbidden.add(freeze_value(ex.inputs))
            index += 1
            made += 1
        if made < need:
            raise RuntimeError(
                f"failed to generate {need} depth-{depth} tasks for {dsl.name} "
                f"{split} seed={seed} condition={condition}; got {made}"
            )
    if global_forbidden_inputs is not None:
        global_forbidden_inputs.update(forbidden)
    if used_signatures is not None:
        used_signatures.update(signatures)
    return tasks


def collect_bigrams(tasks: Iterable[Task]) -> set[tuple[str, str]]:
    found: set[tuple[str, str]] = set()
    for task in tasks:
        found |= program_bigrams(task.canon)
    return found


def idiom_rate(tasks: Sequence[Task]) -> float:
    if not tasks:
        return 0.0
    return sum(1 for t in tasks if t.contains_idiom) / len(tasks)
