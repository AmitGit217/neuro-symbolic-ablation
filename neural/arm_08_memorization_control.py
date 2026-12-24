"""A8: task-id memorization diagnostic. Not a few-shot generalization baseline."""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from benchmark.types import Task
from evaluation.evaluator import evaluate_predictions
from evaluation.leakage import LeakageGuard
from neural.encoding import (
    LMAX_OUT,
    N_VALS,
    POS_MAX,
    VALUE_OFFSET,
    clip_token,
    decode_value,
    encode_value,
)


class TaskNet(nn.Module):
    """Query transducer conditioned on a learned task-id embedding."""

    def __init__(self, n_tasks: int, d_model: int = 32, hidden: int = 64, task_dim: int = 32):
        super().__init__()
        self.val = nn.Embedding(N_VALS + 1, d_model)
        self.pos = nn.Embedding(POS_MAX, d_model)
        self.temb = nn.Embedding(n_tasks, task_dim)
        self.enc = nn.GRU(d_model, hidden // 2, batch_first=True, bidirectional=True)
        self.dec = nn.GRUCell(d_model + task_dim, hidden)
        self.att_k = nn.Linear(hidden, hidden, bias=False)
        self.att_q = nn.Linear(hidden + task_dim, hidden, bias=False)
        self.init = nn.Linear(hidden + task_dim, hidden)
        self.out = nn.Linear(2 * hidden + task_dim, N_VALS + 1)
        self.PAD = N_VALS
        self.EOS = N_VALS
        self.n_tasks = n_tasks
        self.d_model = d_model
        self.hidden = hidden

    def architecture_report(self) -> dict:
        return {
            "name": "TaskNet",
            "parameter_count": int(sum(p.numel() for p in self.parameters())),
            "uses_task_id": True,
            "diagnostic_only": True,
            "inference_inputs": ["task_id", "query"],
        }

    def encode(self, seqs: list[list[int]]):
        batch = len(seqs)
        clipped = [list(q)[:POS_MAX] for q in seqs]
        length = max(1, max((len(q) for q in clipped), default=1))
        ids = torch.full((batch, length), self.PAD, dtype=torch.long)
        for i, query in enumerate(clipped):
            for j, value in enumerate(query):
                ids[i, j] = clip_token(int(value))
        embedded = self.val(ids) + self.pos(torch.arange(length)[None])
        outputs, _ = self.enc(embedded)
        lens = torch.tensor([max(len(q), 1) for q in clipped])
        mask = torch.arange(length)[None] < lens[:, None]
        return outputs, mask

    def fwd(self, tids, queries, targets=None, max_steps=LMAX_OUT + 1):
        query_out, mask = self.encode([list(reversed(q)) for q in queries])
        task_e = self.temb(tids)
        pooled = (query_out * mask[..., None]).sum(1) / mask.sum(1, keepdim=True)
        hidden = torch.tanh(self.init(torch.cat([pooled, task_e], -1)))
        keys = self.att_k(query_out)
        inp = torch.full((len(queries),), self.EOS, dtype=torch.long)
        outs = []
        for t in range(max_steps):
            hidden = self.dec(torch.cat([self.val(inp), task_e], -1), hidden)
            query = self.att_q(torch.cat([hidden, task_e], -1))
            scores = (keys * query[:, None]).sum(-1) + (~mask) * (-1e9)
            ctx = (torch.softmax(scores, -1)[..., None] * query_out).sum(1)
            logits = self.out(torch.cat([hidden, ctx, task_e], -1))
            outs.append(logits)
            if targets is not None:
                inp = torch.tensor(
                    [
                        clip_token(list(reversed(y))[t]) if t < len(y) else self.EOS
                        for y in targets
                    ]
                )
            else:
                inp = logits.argmax(-1)
        return torch.stack(outs, 1)

    def greedy(self, tid: int, queries: Sequence, dsl: str = "lists"):
        self.eval()
        with torch.no_grad():
            logits = self.fwd(
                torch.full((len(queries),), tid, dtype=torch.long),
                [encode_value(q, dsl)[:LMAX_OUT] for q in queries],
            )
        preds = []
        for row in logits.argmax(-1).tolist():
            out = []
            for tok in row:
                if tok == self.EOS:
                    break
                out.append(tok - VALUE_OFFSET)
            preds.append(decode_value(out[::-1], dsl))
        return preds


def train_tasknet(model: TaskNet, data, epochs: int, lr: float, seed: int) -> dict:
    rng = random.Random(seed)
    torch.manual_seed(seed)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    model.train()
    steps = 0
    for _ in range(epochs):
        order = list(range(len(data)))
        rng.shuffle(order)
        for b0 in range(0, len(order), 16):
            batch = [data[i] for i in order[b0 : b0 + 16]]
            tids = torch.tensor([row[0] for row in batch])
            targets = [row[2] for row in batch]
            logits = model.fwd(
                tids,
                [encode_value(row[1])[:LMAX_OUT] for row in batch],
                [encode_value(t)[:LMAX_OUT] for t in targets],
            )
            packed = []
            max_len = int(logits.shape[1])
            for target in targets:
                rev = list(reversed(encode_value(target)[:LMAX_OUT]))[: max_len - 1]
                packed.append(
                    [clip_token(v) for v in rev]
                    + [model.EOS]
                    + [-100] * (max_len - len(rev) - 1)
                )
            loss = F.cross_entropy(
                logits.reshape(-1, logits.shape[-1]),
                torch.tensor(packed).reshape(-1),
                ignore_index=-100,
            )
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            steps += 1
    return {"epochs": epochs, "optimizer_steps": steps, "n_examples": len(data), "lr": lr}


@dataclass
class DiagnosticReport:
    architecture: dict
    train_compute: dict
    records: list[dict]
    note: str = (
        "A8 is a task-id memorization diagnostic. It is not a few-shot generalization baseline."
    )


def run_a8_diagnostic(
    tasks: Sequence[Task],
    epochs: int,
    lr: float,
    seed: int,
    d_model: int = 32,
    hidden: int = 64,
    guard: LeakageGuard | None = None,
) -> DiagnosticReport:
    """Train on the given tasks' support pairs keyed by task id, then score ID/OOD.

    This intentionally uses task identity. It exists to measure memorization.
    """
    tid = {task.task_id: i for i, task in enumerate(tasks)}
    model = TaskNet(len(tasks), d_model=d_model, hidden=hidden)
    data = [
        (tid[task.task_id], ex.inputs, ex.outputs)
        for task in tasks
        for ex in task.support
    ]
    if guard is not None:
        for task in tasks:
            # Support is allowed; final eval examples must not enter training.
            guard.assert_examples_allowed(task.support, context="a8_train.support")
    train_compute = train_tasknet(model, data, epochs=epochs, lr=lr, seed=seed)
    records = []
    for task in tasks:
        pred_id = model.greedy(tid[task.task_id], [ex.inputs for ex in task.id_test], dsl=task.dsl)
        pred_ood = model.greedy(tid[task.task_id], [ex.inputs for ex in task.ood_test], dsl=task.dsl)
        pred_support = model.greedy(
            tid[task.task_id], [ex.inputs for ex in task.support], dsl=task.dsl
        )
        id_metrics = evaluate_predictions(pred_id, task.id_test)
        ood_metrics = evaluate_predictions(pred_ood, task.ood_test)
        support_metrics = evaluate_predictions(pred_support, task.support)
        records.append(
            {
                "task_id": task.task_id,
                "arm": "A8",
                "seed": task.seed,
                "candidate_evaluations": 0,
                "unique_states": 0,
                "duplicates_removed": 0,
                "selected_program": None,
                "support_exact": bool(support_metrics["all_exact"]),
                "validation_exact": False,
                "id_exact": bool(id_metrics["all_exact"]),
                "ood_exact": bool(ood_metrics["all_exact"]),
                "elapsed_ms": 0.0,
                "diagnostic_only": True,
            }
        )
    return DiagnosticReport(
        architecture=model.architecture_report(),
        train_compute=train_compute,
        records=records,
    )
