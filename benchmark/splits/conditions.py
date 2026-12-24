"""Structural generalization condition tags from the Phase 3 specification."""

from __future__ import annotations

STANDARD_IID = "standard_iid"
UNSEEN_COMPOSITIONS = "unseen_compositions"
NO_IDIOMS = "no_idioms"
HIGH_IDIOM_REUSE = "high_idiom_reuse"
LONGER_INPUTS = "longer_inputs"
LARGER_VALUES = "larger_values"
CROSS_DSL = "cross_dsl"

ALL_CONDITIONS: tuple[str, ...] = (
    STANDARD_IID,
    UNSEEN_COMPOSITIONS,
    NO_IDIOMS,
    HIGH_IDIOM_REUSE,
    LONGER_INPUTS,
    LARGER_VALUES,
    CROSS_DSL,
)

CONDITION_DOCS: dict[str, str] = {
    STANDARD_IID: "Within-distribution tasks drawn from the familiar input and program family.",
    UNSEEN_COMPOSITIONS: (
        "Known primitives combined in bigrams that are absent from meta-train and earlier waves."
    ),
    NO_IDIOMS: (
        "Target programs sampled uniformly with no deliberate recurring 2-op idiom injection."
    ),
    HIGH_IDIOM_REUSE: "Target programs sampled with genuine recurring reusable 2-op structures.",
    LONGER_INPUTS: "Input-length extrapolation beyond the training length range.",
    LARGER_VALUES: "Numeric or alphabet-range extrapolation beyond the training value range.",
    CROSS_DSL: "Transfer evaluation between different DSL families.",
}


def assert_known_condition(name: str) -> str:
    if name not in ALL_CONDITIONS:
        raise ValueError(f"unknown structural condition {name!r}")
    return name
