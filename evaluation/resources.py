"""Wall-clock, CPU time, peak RAM, primitive ops, and neural eval counts."""

from __future__ import annotations

import os
import time
from dataclasses import dataclass, field

import psutil


@dataclass
class ResourceSnapshot:
    wall_ms: float
    cpu_ms: float
    peak_rss_bytes: int
    primitive_ops: int
    neural_evals: int
    candidate_evaluations: int


@dataclass
class ResourceMonitor:
    primitive_ops: int = 0
    neural_evals: int = 0
    candidate_evaluations: int = 0
    _wall0: float = field(default=0.0, init=False)
    _cpu0: float = field(default=0.0, init=False)
    _peak: int = field(default=0, init=False)
    _proc: psutil.Process = field(default_factory=lambda: psutil.Process(os.getpid()))

    def start(self) -> None:
        self._wall0 = time.perf_counter()
        self._cpu0 = time.process_time()
        self._peak = self._rss()

    def sample(self) -> None:
        self._peak = max(self._peak, self._rss())

    def add_primitive_ops(self, n: int) -> None:
        self.primitive_ops += int(n)

    def add_neural_evals(self, n: int) -> None:
        self.neural_evals += int(n)

    def add_candidate_evaluations(self, n: int) -> None:
        self.candidate_evaluations += int(n)

    def stop(self) -> ResourceSnapshot:
        self.sample()
        return ResourceSnapshot(
            wall_ms=(time.perf_counter() - self._wall0) * 1000.0,
            cpu_ms=(time.process_time() - self._cpu0) * 1000.0,
            peak_rss_bytes=self._peak,
            primitive_ops=self.primitive_ops,
            neural_evals=self.neural_evals,
            candidate_evaluations=self.candidate_evaluations,
        )

    def _rss(self) -> int:
        return int(self._proc.memory_info().rss)
