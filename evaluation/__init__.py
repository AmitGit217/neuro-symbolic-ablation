"""Common evaluation, leakage guards, metrics, resources, and metadata."""

from evaluation.evaluator import evaluate_program, evaluate_predictions
from evaluation.leakage import LeakageError, LeakageGuard
from evaluation.metadata import collect_metadata
from evaluation.metrics import summarize_records
from evaluation.resources import ResourceMonitor
from evaluation.statistics import primary_paired_analysis

__all__ = [
    "evaluate_program",
    "evaluate_predictions",
    "LeakageError",
    "LeakageGuard",
    "collect_metadata",
    "summarize_records",
    "ResourceMonitor",
    "primary_paired_analysis",
]
