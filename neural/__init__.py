"""Neural arms: transducer, guidance, daydreaming, abstractions, and A8 diagnostic."""

from neural.abstraction_model import discover_abstractions
from neural.arm_08_memorization_control import TaskNet, run_a8_diagnostic
from neural.daydreaming import generate_daydream_batch
from neural.guidance import NeuralGuide, train_guide
from neural.transducer import SupportConditionedTransducer, run_a4

__all__ = [
    "TaskNet",
    "run_a8_diagnostic",
    "SupportConditionedTransducer",
    "run_a4",
    "NeuralGuide",
    "train_guide",
    "generate_daydream_batch",
    "discover_abstractions",
]
