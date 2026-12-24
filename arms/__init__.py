"""Nine experimental arms for the Phase 2 controlled ablation."""

from arms.arm_00_bfs import run_arm as run_a0
from arms.arm_01_partial_credit import run_arm as run_a1
from arms.arm_02_macros import run_arm as run_a2
from arms.arm_03_dedup import run_arm as run_a3
from arms.arm_04_transducer import run_arm as run_a4
from arms.arm_05_guidance import run_arm as run_a5
from arms.arm_06_daydreaming import run_arm as run_a6
from arms.arm_07_abstraction import run_arm as run_a7
from arms.arm_08_memorization_control import run_arm as run_a8

ARM_RUNNERS = {
    "A0": run_a0,
    "A1": run_a1,
    "A2": run_a2,
    "A3": run_a3,
    "A4": run_a4,
    "A5": run_a5,
    "A6": run_a6,
    "A7": run_a7,
    "A8": run_a8,
}

__all__ = ["ARM_RUNNERS"]
