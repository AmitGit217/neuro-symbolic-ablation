"""Shared tiny fixtures. Universe construction stays at depth 2 for speed."""

from __future__ import annotations

import pytest

from benchmark.generator import GenerationConfig, generate_split
from benchmark.splits import SPLIT_DEVELOPMENT, SPLIT_EVALUATION, SPLIT_META_TRAIN
from evaluation.leakage import LeakageGuard
from library.library import Library


@pytest.fixture(scope="session")
def tiny_config() -> GenerationConfig:
    return GenerationConfig(
        max_hidden_depth=2,
        counts_by_depth=((1, 2), (2, 2), (3, 0), (4, 0)),
        idiom_enrichment=False,
    )


@pytest.fixture(scope="session")
def meta_tasks(tiny_config):
    return generate_split(SPLIT_META_TRAIN, 200, tiny_config)


@pytest.fixture(scope="session")
def dev_tasks(tiny_config):
    return generate_split(SPLIT_DEVELOPMENT, 100, tiny_config)


@pytest.fixture(scope="session")
def eval_tasks(tiny_config):
    return generate_split(SPLIT_EVALUATION, 0, tiny_config)


@pytest.fixture
def library() -> Library:
    return Library()


@pytest.fixture
def guard(dev_tasks, eval_tasks, meta_tasks) -> LeakageGuard:
    g = LeakageGuard()
    g.register_final_eval(list(meta_tasks) + list(dev_tasks) + list(eval_tasks))
    return g
