"""A6 synthetic daydreaming with four required controls and full traceability."""

from __future__ import annotations

import random
from collections import Counter
from dataclasses import asdict, dataclass, field
from typing import Any, Sequence

from benchmark.dsl import get_dsl
from benchmark.interpreter import run_base
from benchmark.types import Example
from benchmark.values import freeze_value
from evaluation.leakage import LeakageGuard
from library.library import Library
from neural.guidance import NeuralGuide, VerifiedGuideSample, train_guide

DAYDREAM_CONTROLS = (
    "none",
    "random",
    "library",
    "difficulty_controlled",
)

CONTROL_DESCRIPTIONS = {
    "none": "No daydreaming. Equivalent to A5.",
    "random": "Random synthetic programs that ignore library structure.",
    "library": "Programs sampled from the current verified library.",
    "difficulty_controlled": "Library samples whose depth matches previously verified programs.",
}


@dataclass(frozen=True)
class DaydreamGenerationParams:
    mode: str
    n_programs: int
    n_examples: int
    max_program_length: int
    seed: int
    support_length: tuple[int, int] = (4, 6)
    support_value_range: int = 5
    value_cap: int = 400
    source_wave: int = 0
    dsl: str = "lists"


@dataclass
class DaydreamRecord:
    program: tuple[str, ...]
    library_components: tuple[str, ...]
    expansion: tuple[str, ...]
    seed: int
    mode: str
    generation_params: dict[str, Any]
    n_examples: int
    support: tuple[Example, ...]
    source_wave: int

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["program"] = list(self.program)
        payload["library_components"] = list(self.library_components)
        payload["expansion"] = list(self.expansion)
        payload["support"] = [
            {"inputs": ex.inputs, "outputs": ex.outputs} for ex in self.support
        ]
        return payload


@dataclass
class DaydreamBatch:
    mode: str
    records: list[DaydreamRecord]
    diversity: dict[str, Any]
    synthetic_data_volume: dict[str, int]
    generation_params: dict[str, Any]
    seed: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "mode": self.mode,
            "records": [rec.to_dict() for rec in self.records],
            "diversity": self.diversity,
            "synthetic_data_volume": self.synthetic_data_volume,
            "generation_params": self.generation_params,
            "seed": self.seed,
            "control_description": CONTROL_DESCRIPTIONS[self.mode],
        }


def _sample_inputs(rng: random.Random, params: DaydreamGenerationParams):
    dsl = get_dsl(params.dsl)
    return dsl.sample_input(rng, params.support_length, params.support_value_range)


def _examples_for_program(
    expansion: Sequence[str],
    rng: random.Random,
    params: DaydreamGenerationParams,
    guard: LeakageGuard | None,
) -> tuple[Example, ...] | None:
    examples: list[Example] = []
    tries = 0
    seen: set = set()
    while len(examples) < params.n_examples and tries < params.n_examples * 40:
        tries += 1
        xs = _sample_inputs(rng, params)
        dsl = get_dsl(params.dsl)
        key = freeze_value(xs)
        if key in seen:
            continue
        try:
            ys = run_base(expansion, xs, dsl_name=params.dsl)
        except Exception:
            continue
        if not dsl.is_acceptable_output(ys):
            continue
        example = Example(dsl.freeze(xs), dsl.freeze(ys))
        if guard is not None and guard.detect([example], context="daydream.synthetic_example"):
            continue
        seen.add(key)
        examples.append(example)
    if len(examples) < params.n_examples:
        return None
    if all(freeze_value(ex.inputs) == freeze_value(ex.outputs) for ex in examples):
        return None
    return tuple(examples)


def _choose_library_program(
    library: Library,
    rng: random.Random,
    max_len: int,
    depth: int | None = None,
) -> tuple[tuple[str, ...], tuple[str, ...]]:
    n = len(library.names)
    length = depth if depth is not None else rng.randint(1, max_len)
    length = max(1, min(length, max_len))
    names = tuple(library.names[rng.randrange(n)] for _ in range(length))
    expansion = library.expand_names(names)
    return names, expansion


def _choose_random_program(
    rng: random.Random, max_len: int, depth: int | None = None, dsl_name: str = "lists"
) -> tuple[tuple[str, ...], tuple[str, ...]]:
    length = depth if depth is not None else rng.randint(1, max_len)
    length = max(1, min(length, max_len))
    names_src = library_base_names(dsl_name)
    names = tuple(names_src[rng.randrange(len(names_src))] for _ in range(length))
    return names, names


def library_base_names(dsl_name: str | None) -> tuple[str, ...]:
    return get_dsl(dsl_name or "lists").primitive_names


def diversity_metrics(records: Sequence[DaydreamRecord]) -> dict[str, Any]:
    programs = [rec.expansion for rec in records]
    unique_programs = {prog for prog in programs}
    depths = [len(prog) for prog in programs]
    behaviors = []
    for rec in records:
        behaviors.append(tuple(ex.outputs for ex in rec.support))
    unique_behaviors = set(behaviors)
    component_counts = Counter(name for rec in records for name in rec.library_components)
    return {
        "n_programs": len(records),
        "n_unique_programs": len(unique_programs),
        "n_unique_behaviors": len(unique_behaviors),
        "mean_expanded_length": float(sum(depths) / len(depths)) if depths else 0.0,
        "depth_histogram": dict(Counter(depths)),
        "component_histogram": dict(component_counts),
        "unique_program_fraction": (len(unique_programs) / len(records)) if records else 0.0,
    }


def generate_daydream_batch(
    library: Library,
    params: DaydreamGenerationParams,
    verified_depths: Sequence[int] | None = None,
    guard: LeakageGuard | None = None,
) -> DaydreamBatch:
    if params.mode not in DAYDREAM_CONTROLS:
        raise ValueError(f"unknown daydream mode {params.mode}")
    rng = random.Random(params.seed)
    records: list[DaydreamRecord] = []
    if params.mode == "none":
        batch = DaydreamBatch(
            mode="none",
            records=[],
            diversity=diversity_metrics([]),
            synthetic_data_volume={"n_programs": 0, "n_examples": 0, "n_support_pairs": 0},
            generation_params=asdict(params),
            seed=params.seed,
        )
        return batch

    depths = list(verified_depths or [])
    tries = 0
    while len(records) < params.n_programs and tries < params.n_programs * 25:
        tries += 1
        target_depth = None
        if params.mode == "difficulty_controlled" and depths:
            target_depth = depths[rng.randrange(len(depths))]
        if params.mode == "random":
            names, expansion = _choose_random_program(
                rng, params.max_program_length, target_depth, dsl_name=params.dsl
            )
        else:
            names, expansion = _choose_library_program(
                library, rng, params.max_program_length, target_depth
            )
        support = _examples_for_program(expansion, rng, params, guard)
        if support is None:
            continue
        records.append(
            DaydreamRecord(
                program=names,
                library_components=names,
                expansion=tuple(expansion),
                seed=params.seed,
                mode=params.mode,
                generation_params=asdict(params),
                n_examples=len(support),
                support=support,
                source_wave=params.source_wave,
            )
        )
    volume = {
        "n_programs": len(records),
        "n_examples": sum(rec.n_examples for rec in records),
        "n_support_pairs": sum(rec.n_examples for rec in records),
    }
    return DaydreamBatch(
        mode=params.mode,
        records=records,
        diversity=diversity_metrics(records),
        synthetic_data_volume=volume,
        generation_params=asdict(params),
        seed=params.seed,
    )


def samples_from_daydream(batch: DaydreamBatch) -> list[VerifiedGuideSample]:
    samples: list[VerifiedGuideSample] = []
    for rec in batch.records:
        samples.append(
            VerifiedGuideSample(
                support=rec.support,
                program=rec.program,
                independently_validated=True,
                source_wave=rec.source_wave,
                source_split="synthetic_daydream",
            )
        )
    return samples


def update_guide_with_daydreams(
    guide: NeuralGuide,
    library: Library,
    batch: DaydreamBatch,
    epochs: int,
    lr: float,
    seed: int,
    guard: LeakageGuard | None = None,
) -> dict[str, Any]:
    samples = samples_from_daydream(batch)
    report = train_guide(
        guide,
        samples,
        epochs=epochs,
        lr=lr,
        seed=seed,
        library_names=library.names,
        library_expansions=library.expansions,
        guard=guard,
    )
    report["daydream_mode"] = batch.mode
    report["synthetic_data_volume"] = batch.synthetic_data_volume
    report["diversity"] = batch.diversity
    return report


@dataclass
class DaydreamLog:
    batches: list[dict[str, Any]] = field(default_factory=list)

    def record(self, batch: DaydreamBatch) -> None:
        self.batches.append(batch.to_dict())
