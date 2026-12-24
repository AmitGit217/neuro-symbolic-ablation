"""Wave assignment so later tasks can use library updates from earlier waves."""

from __future__ import annotations

from typing import Sequence

from benchmark.types import Task

WAVES = (1, 2, 3)


def wave_for_depth(depth: int) -> int:
    if depth <= 2:
        return 1
    if depth == 3:
        return 2
    return 3


def split_waves(tasks: Sequence[Task]) -> dict[int, list[Task]]:
    grouped: dict[int, list[Task]] = {wave: [] for wave in WAVES}
    for task in tasks:
        grouped[wave_for_depth(task.depth)].append(task)
    return grouped
