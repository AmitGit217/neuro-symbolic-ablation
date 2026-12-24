"""A5 neural guidance for best-first expansion.

The guide scores candidate library symbols from support examples and a partial
program. It never receives hidden target programs, final evaluation outputs,
evaluation task ids, or future-task information.
"""

from __future__ import annotations

import inspect
import random
from collections import Counter
from dataclasses import dataclass, field
from typing import Any, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from benchmark.dsl import BASE_NAMES, get_dsl
from benchmark.types import Example, Task, TaskPublicView
from benchmark.values import flatten_numbers
from evaluation.leakage import LeakageError, LeakageGuard

NFEAT_PAIR = 16
FEAT_DIM = 2 * NFEAT_PAIR
START_TOK = len(BASE_NAMES)
FORBIDDEN_TRAIN_KEYS = frozenset(
    {
        "id_test",
        "ood_test",
        "canon",
        "min_progs",
        "task_id",
        "target_program",
        "hidden_program",
        "final_eval",
    }
)


def _stats(values: Sequence[int]) -> list[float]:
    if not values:
        return [0.0, 0.0, 0.0, 0.0]
    arr = np.asarray(values, dtype=np.float64)
    return [float(len(values)), float(arr.mean()), float(arr.std()), float(np.median(arr))]


def pair_features(inputs, outputs) -> list[float]:
    xin = flatten_numbers(inputs)
    yout = flatten_numbers(outputs)
    sx = _stats(xin)
    sy = _stats(yout)
    try:
        sorted_flag = float(list(yout) == sorted(yout))
        rev_sorted = float(list(yout) == sorted(yout, reverse=True))
        reversed_flag = float(list(yout) == list(xin[::-1]))
        positive = float(all(v > 0 for v in yout)) if yout else 0.0
        even = float(all(int(v) % 2 == 0 for v in yout)) if yout else 0.0
        cx, cy = Counter(xin), Counter(yout)
        same = float(cx == cy)
        uniq = len(set(yout)) / max(len(yout), 1)
    except TypeError:
        sorted_flag = rev_sorted = reversed_flag = positive = even = same = uniq = 0.0
    feats = [
        sx[0] / 10.0,
        sx[1] / 10.0,
        sx[2] / 10.0,
        sx[3] / 10.0,
        sy[0] / 10.0,
        sy[1] / 20.0,
        sy[2] / 20.0,
        sy[3] / 20.0,
        sy[0] / max(sx[0], 1.0),
        sorted_flag,
        rev_sorted,
        reversed_flag,
        positive,
        even,
        same,
        uniq,
    ]
    if len(feats) != NFEAT_PAIR:
        raise RuntimeError(f"expected {NFEAT_PAIR} pair features, got {len(feats)}")
    return feats


def support_features(support: Sequence[Example] | Sequence[tuple[list[int], list[int]]]) -> np.ndarray:
    pairs: list[tuple[list[int], list[int]]] = []
    for item in support:
        if isinstance(item, Example):
            pairs.append((item.inputs, item.outputs))
        else:
            pairs.append((item[0], item[1]))
    if not pairs:
        return np.zeros(FEAT_DIM, dtype=np.float32)
    matrix = np.array([pair_features(x, y) for x, y in pairs], dtype=np.float32)
    return np.concatenate([matrix.mean(0), matrix.std(0)]).astype(np.float32)


def _base_token(name: str, base_names: Sequence[str] = BASE_NAMES) -> int:
    if name in base_names:
        return base_names.index(name)
    return min(len(base_names), 63)


@dataclass(frozen=True)
class VerifiedGuideSample:
    """Independently validated program used as a guidance training target.

    Hidden canons, final eval examples, and task ids are intentionally absent.
    """

    support: tuple[Example, ...]
    program: tuple[str, ...]
    independently_validated: bool
    source_wave: int
    source_split: str

    def assert_clean(self) -> None:
        if not self.independently_validated:
            raise LeakageError("guidance training requires independent validation")
        if not self.program:
            raise ValueError("verified program must be non-empty")
        if not self.support:
            raise ValueError("verified sample must include support examples")


class NeuralGuide(nn.Module):
    """Prefix-conditioned scorer: P(next symbol | support features, previous symbols)."""

    def __init__(self, hidden: int = 64, max_symbols: int = 64):
        super().__init__()
        self.hidden = hidden
        self.max_symbols = max_symbols
        self.emb = nn.Embedding(64, 12)
        self.base_names: tuple[str, ...] = BASE_NAMES
        self.net = nn.Sequential(
            nn.Linear(FEAT_DIM + 2 * 12, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
        )
        self.head = nn.Linear(hidden, max_symbols)
        self.trained = False
        self.symbol_index: dict[str, int] = {name: i for i, name in enumerate(BASE_NAMES)}
        self.expansions: dict[str, tuple[str, ...]] = {name: (name,) for name in BASE_NAMES}
        self.neural_evals = 0
        self._cache: dict[tuple, np.ndarray] = {}

    def architecture_report(self) -> dict[str, Any]:
        return {
            "name": "NeuralGuide",
            "parameter_count": int(sum(p.numel() for p in self.parameters())),
            "uses_task_id": False,
            "inference_inputs": ["support_examples", "partial_program", "candidate_primitive"],
            "forward_signature": str(inspect.signature(self.score_expansion)),
            "trained": self.trained,
        }

    def bind_dsl(self, dsl_name: str) -> None:
        self.base_names = get_dsl(dsl_name).primitive_names
        self.symbol_index = {name: i for i, name in enumerate(self.base_names)}
        self.expansions = {name: (name,) for name in self.base_names}
        self._cache.clear()

    def sync_library(self, names: Sequence[str], expansions: Sequence[Sequence[str]]) -> None:
        for name, expansion in zip(names, expansions):
            self.expansions[name] = tuple(expansion)
            if name not in self.symbol_index:
                idx = len(self.symbol_index)
                if idx >= self.max_symbols:
                    raise RuntimeError("neural guide exceeded max_symbols")
                self.symbol_index[name] = idx
        self._cache.clear()

    def _prefix_tokens(self, partial_program: Sequence[str]) -> tuple[int, int]:
        expanded: list[str] = []
        for name in partial_program:
            expanded.extend(self.expansions.get(name, (name,)))
        start = min(len(self.base_names), 63)
        p1 = _base_token(expanded[-1], self.base_names) if expanded else start
        p2 = _base_token(expanded[-2], self.base_names) if len(expanded) >= 2 else start
        return p1, p2

    def _logits(self, feats: np.ndarray, partial_program: Sequence[str]) -> torch.Tensor:
        p1, p2 = self._prefix_tokens(partial_program)
        feat_t = torch.tensor(feats[None], dtype=torch.float32)
        e = torch.cat(
            [self.emb(torch.tensor([p1])), self.emb(torch.tensor([p2]))],
            dim=-1,
        )
        hidden = self.net(torch.cat([feat_t, e], dim=-1))
        return self.head(hidden)[0]

    def score_expansion(
        self,
        support_examples: Sequence[Example],
        partial_program: Sequence[str],
        candidate_primitive: str,
    ) -> float:
        """Return a guidance score for expanding `partial_program` with `candidate_primitive`."""
        self.neural_evals += 1
        if not self.trained:
            return 0.0
        key = (
            tuple((ex.inputs, ex.outputs) for ex in support_examples),
            tuple(partial_program),
        )
        cached = self._cache.get(key)
        if cached is None:
            feats = support_features(support_examples)
            self.eval()
            with torch.no_grad():
                logits = self._logits(feats, partial_program)
                # Probabilities keep guidance on the same [0, 1] scale as partial credit.
                cached = torch.softmax(logits, dim=-1).cpu().numpy()
            self._cache[key] = cached
        idx = self.symbol_index.get(candidate_primitive)
        if idx is None:
            return 0.0
        return float(cached[idx])

    def log_probs_for_library(
        self, support: Sequence[Example], partial_program: Sequence[str], names: Sequence[str]
    ) -> dict[str, float]:
        return {
            name: self.score_expansion(support, partial_program, name) for name in names
        }


def _assert_score_expansion_interface() -> None:
    params = inspect.signature(NeuralGuide.score_expansion).parameters
    expected = ["self", "support_examples", "partial_program", "candidate_primitive"]
    if list(params) != expected:
        raise RuntimeError(f"score_expansion signature drifted: {list(params)}")
    forbidden = {"task_id", "tid", "canon", "id_test", "ood_test", "target_program"}
    leaked = forbidden.intersection(params)
    if leaked:
        raise RuntimeError(f"score_expansion exposes forbidden parameters: {leaked}")


_assert_score_expansion_interface()


def samples_from_verified_programs(
    views: Sequence[TaskPublicView],
    programs: Sequence[tuple[str, ...] | None],
    independently_validated: Sequence[bool],
    source_wave: int,
    source_split: str,
    guard: LeakageGuard | None = None,
) -> list[VerifiedGuideSample]:
    samples: list[VerifiedGuideSample] = []
    for view, program, ok in zip(views, programs, independently_validated):
        if guard is not None:
            guard.assert_no_final_eval_fields(view, context="guidance.train.view")
            guard.assert_examples_allowed(view.support, context="guidance.train.support")
            guard.assert_examples_allowed(view.validation, context="guidance.train.validation")
        if program is None or not ok:
            continue
        sample = VerifiedGuideSample(
            support=tuple(view.support),
            program=tuple(program),
            independently_validated=True,
            source_wave=int(source_wave),
            source_split=str(source_split),
        )
        sample.assert_clean()
        samples.append(sample)
    return samples


def refuse_forbidden_training_payload(payload: Any, context: str = "guidance.train") -> None:
    if isinstance(payload, Task):
        raise LeakageError(f"{context} received a full Task with hidden targets and final eval")
    if isinstance(payload, dict):
        leaked = FORBIDDEN_TRAIN_KEYS.intersection(payload)
        if leaked:
            raise LeakageError(f"{context} payload contains forbidden keys: {sorted(leaked)}")
        for value in payload.values():
            refuse_forbidden_training_payload(value, context)
    elif isinstance(payload, (list, tuple)):
        for item in payload:
            refuse_forbidden_training_payload(item, context)


def train_guide(
    guide: NeuralGuide,
    samples: Sequence[VerifiedGuideSample],
    epochs: int,
    lr: float,
    seed: int,
    library_names: Sequence[str] | None = None,
    library_expansions: Sequence[Sequence[str]] | None = None,
    guard: LeakageGuard | None = None,
) -> dict[str, Any]:
    refuse_forbidden_training_payload(samples)
    if library_names is not None and library_expansions is not None:
        guide.sync_library(library_names, library_expansions)
    clean: list[VerifiedGuideSample] = []
    for sample in samples:
        if not isinstance(sample, VerifiedGuideSample):
            raise TypeError("guidance training accepts VerifiedGuideSample only")
        sample.assert_clean()
        if guard is not None:
            guard.assert_examples_allowed(sample.support, context="guidance.train.support")
        clean.append(sample)
    if not clean:
        return {
            "epochs": epochs,
            "optimizer_steps": 0,
            "n_samples": 0,
            "n_updates": 0,
            "lr": lr,
            "seed": seed,
        }

    rng = random.Random(seed)
    torch.manual_seed(seed)
    np.random.seed(seed)
    opt = torch.optim.Adam(guide.parameters(), lr=lr)
    instances: list[tuple[np.ndarray, tuple[str, ...], str]] = []
    for sample in clean:
        feats = support_features(sample.support)
        for i, symbol in enumerate(sample.program):
            instances.append((feats, sample.program[:i], symbol))
            if symbol not in guide.symbol_index:
                guide.sync_library([symbol], [guide.expansions.get(symbol, (symbol,))])

    steps = 0
    guide.train()
    for _ in range(epochs):
        order = list(range(len(instances)))
        rng.shuffle(order)
        for idx in order:
            feats, prefix, target = instances[idx]
            logits = guide._logits(feats, prefix)
            target_idx = guide.symbol_index[target]
            loss = F.cross_entropy(logits[None, :], torch.tensor([target_idx]))
            opt.zero_grad()
            loss.backward()
            opt.step()
            steps += 1
    guide.trained = True
    guide._cache.clear()
    return {
        "epochs": epochs,
        "optimizer_steps": steps,
        "n_samples": len(clean),
        "n_updates": len(instances),
        "lr": lr,
        "seed": seed,
        "source_waves": sorted({s.source_wave for s in clean}),
        "source_splits": sorted({s.source_split for s in clean}),
    }


@dataclass
class GuideTrainLog:
    events: list[dict[str, Any]] = field(default_factory=list)

    def record(self, payload: dict[str, Any]) -> None:
        self.events.append(payload)
