"""Shared arm context and result types."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Sequence

from benchmark.types import Task
from evaluation.leakage import LeakageGuard
from search.best_first import GuidanceWeights
from search.scoring import PartialCreditWeights


PRIMARY_ARMS = ("A0", "A1", "A2", "A3", "A4", "A5", "A6", "A7", "A8")
SEARCH_ARMS = ("A0", "A1", "A2", "A3", "A5", "A6", "A7")


@dataclass
class ArmContext:
    tasks: Sequence[Task]
    meta_train: Sequence[Task]
    budget: int
    max_program_length: int
    seed: int
    weights: PartialCreditWeights = field(default_factory=PartialCreditWeights)
    depth_penalty: float = 0.2
    guidance_weights: GuidanceWeights = field(default_factory=GuidanceWeights)
    neural_epochs: int = 4
    neural_lr: float = 0.003
    guide_epochs: int = 2
    guide_lr: float = 0.003
    daydream_programs: int = 8
    daydream_mode: str = "library"
    require_validation: bool = True
    syntactic_dedup: bool = True
    behavioral_dedup: bool = True
    guard: LeakageGuard | None = None
    extra: dict[str, Any] = field(default_factory=dict)


@dataclass
class ArmResult:
    arm_id: str
    records: list[dict]
    resources: dict[str, Any]
    extras: dict[str, Any] = field(default_factory=dict)
