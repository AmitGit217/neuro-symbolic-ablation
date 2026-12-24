"""Neural arms: support-conditioned transducer (A4) and task-id diagnostic (A8)."""

from neural.arm_08_memorization_control import TaskNet, run_a8_diagnostic
from neural.transducer import SupportConditionedTransducer, run_a4

__all__ = [
    "TaskNet",
    "run_a8_diagnostic",
    "SupportConditionedTransducer",
    "run_a4",
]
