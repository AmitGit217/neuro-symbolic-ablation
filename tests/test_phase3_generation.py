"""Depth 1-8 generation, balanced distributions, and structural conditions."""

from __future__ import annotations

from collections import Counter

from benchmark.dsl import FAMILY_NAMES, get_dsl
from benchmark.generators.family import (
    FamilyGenerationConfig,
    collect_bigrams,
    generate_family_split,
    held_out_bigrams,
    idiom_rate,
    training_bigrams,
)
from benchmark.splits.conditions import (
    ALL_CONDITIONS,
    HIGH_IDIOM_REUSE,
    LARGER_VALUES,
    LONGER_INPUTS,
    NO_IDIOMS,
    STANDARD_IID,
    UNSEEN_COMPOSITIONS,
)
from search.scoring import partial_score, similarity_for


def _cfg(dsl: str, condition: str = STANDARD_IID, n: int = 8) -> FamilyGenerationConfig:
    depths = tuple((d, 1) for d in range(1, 9))
    if condition == UNSEEN_COMPOSITIONS:
        depths = tuple((d, 1) for d in range(1, 9))
    return FamilyGenerationConfig(
        dsl=dsl,
        condition=condition,
        n_tasks=n,
        max_depth=8,
        counts_by_depth=depths,
    )


def test_all_seven_conditions_are_named():
    assert ALL_CONDITIONS == (
        "standard_iid",
        "unseen_compositions",
        "no_idioms",
        "high_idiom_reuse",
        "longer_inputs",
        "larger_values",
        "cross_dsl",
    )


def test_depth_1_to_8_balanced_across_families():
    for dsl in FAMILY_NAMES:
        tasks = generate_family_split("evaluation", 0, _cfg(dsl))
        depths = Counter(t.depth for t in tasks)
        assert set(depths) == set(range(1, 9))
        assert all(count == 1 for count in depths.values())
        assert all(t.dsl == dsl for t in tasks)
        rebuilt = generate_family_split("evaluation", 0, _cfg(dsl))
        assert [t.to_canonical_dict() for t in tasks] == [t.to_canonical_dict() for t in rebuilt]


def test_unseen_compositions_have_zero_bigram_overlap_with_training():
    for dsl in FAMILY_NAMES:
        train = generate_family_split(
            "meta_train",
            200,
            FamilyGenerationConfig(
                dsl=dsl,
                condition=STANDARD_IID,
                n_tasks=16,
                counts_by_depth=tuple((d, 2) for d in range(1, 9)),
            ),
        )
        unseen = generate_family_split(
            "evaluation",
            1,
            _cfg(dsl, UNSEEN_COMPOSITIONS),
        )
        train_grams = collect_bigrams(train)
        unseen_grams = collect_bigrams(unseen)
        assert train_grams.isdisjoint(unseen_grams)
        held = held_out_bigrams(get_dsl(dsl))
        allowed = training_bigrams(get_dsl(dsl))
        assert train_grams <= allowed
        assert unseen_grams <= held
        assert unseen_grams


def test_no_idioms_and_high_idiom_reuse_differ():
    no = generate_family_split(
        "evaluation",
        3,
        FamilyGenerationConfig(
            dsl="lists",
            condition=NO_IDIOMS,
            n_tasks=16,
            counts_by_depth=tuple((d, 2) for d in range(1, 9)),
        ),
    )
    high = generate_family_split(
        "evaluation",
        3,
        FamilyGenerationConfig(
            dsl="lists",
            condition=HIGH_IDIOM_REUSE,
            n_tasks=16,
            counts_by_depth=tuple((d, 2) for d in range(1, 9)),
        ),
    )
    assert idiom_rate(high) > idiom_rate(no)
    assert idiom_rate(high) >= 0.5
    # no_idioms samples uniformly and does not inject idioms.
    assert all(t.condition == NO_IDIOMS for t in no)
    assert all(t.condition == HIGH_IDIOM_REUSE for t in high)


def test_longer_inputs_and_larger_values_shift_support():
    base = generate_family_split("evaluation", 4, _cfg("lists", STANDARD_IID))
    longer = generate_family_split("evaluation", 4, _cfg("lists", LONGER_INPUTS))
    larger = generate_family_split("evaluation", 4, _cfg("lists", LARGER_VALUES))
    base_len = sum(len(ex.inputs) for t in base for ex in t.support) / (len(base) * 4)
    long_len = sum(len(ex.inputs) for t in longer for ex in t.support) / (len(longer) * 4)
    assert long_len > base_len
    base_max = max(abs(v) for t in base for ex in t.support for v in ex.inputs)
    large_max = max(abs(v) for t in larger for ex in t.support for v in ex.inputs)
    assert large_max >= base_max


def test_partial_credit_is_defined_for_every_value_kind():
    assert similarity_for([1, 2, 3], [1, 2, 3], dsl="lists") == 1.0
    assert similarity_for((3, 4), (3, 5), dsl="arithmetic") < 1.0
    assert similarity_for("abc", "abc", dsl="strings") == 1.0
    assert similarity_for("abc", "abd", dsl="strings") < 1.0
    grid = ((1, 2), (3, 4))
    assert similarity_for(grid, grid, dsl="grids") == 1.0
    assert partial_score(["ab"], ["ac"], dsl="strings") < 1.0
