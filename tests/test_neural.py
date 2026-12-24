"""A4 support conditioning and A8 diagnostic separation."""

from __future__ import annotations

import inspect

from neural.arm_08_memorization_control import TaskNet, run_a8_diagnostic
from neural.transducer import SupportConditionedTransducer, run_a4


def test_a4_predict_uses_support_and_query_only():
    model = SupportConditionedTransducer(d_model=16, hidden=32)
    support_sig = inspect.signature(model.predict)
    assert list(support_sig.parameters) == ["support", "queries"]


def test_a4_trains_only_on_meta_train(meta_tasks, dev_tasks, guard):
    report = run_a4(
        meta_train_tasks=meta_tasks,
        eval_tasks=dev_tasks[:1],
        epochs=1,
        lr=0.003,
        seed=0,
        d_model=16,
        hidden=32,
        guard=guard,
    )
    assert report.architecture["uses_task_id"] is False
    assert report.architecture["parameter_count"] > 0
    assert report.train_compute["n_tasks"] == len(meta_tasks)
    assert report.records[0]["arm"] == "A4"


def test_a4_refuses_non_meta_train(dev_tasks):
    try:
        run_a4(
            meta_train_tasks=dev_tasks,
            eval_tasks=dev_tasks[:1],
            epochs=1,
            lr=0.003,
            seed=0,
            d_model=16,
            hidden=32,
        )
        raised = False
    except ValueError:
        raised = True
    assert raised


def test_a8_is_marked_diagnostic(dev_tasks, guard):
    report = run_a8_diagnostic(
        tasks=dev_tasks[:2],
        epochs=1,
        lr=0.003,
        seed=0,
        d_model=16,
        hidden=32,
        guard=guard,
    )
    assert report.architecture["uses_task_id"] is True
    assert report.architecture["diagnostic_only"] is True
    assert "memorization diagnostic" in report.note
    model = TaskNet(2, d_model=16, hidden=32)
    assert hasattr(model, "temb")
