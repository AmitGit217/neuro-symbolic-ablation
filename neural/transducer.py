"""A4: genuine support-conditioned few-shot neural transducer.

Inference inputs are the four support (input, output) pairs plus a query list.
Task identity is not a feature. Evaluation tasks are never used for training.
"""

from __future__ import annotations

import inspect
import random
from dataclasses import dataclass
from typing import Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from benchmark.types import Example, Task, TaskPublicView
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
    infer_dsl,
)


class SupportConditionedTransducer(nn.Module):
    """GRU encoder-decoder with attention. Task context comes only from support pairs."""

    def __init__(self, d_model: int = 32, hidden: int = 64):
        super().__init__()
        self.val_emb = nn.Embedding(N_VALS + 1, d_model)
        self.pos_emb = nn.Embedding(POS_MAX, d_model)
        self.enc = nn.GRU(d_model, hidden // 2, batch_first=True, bidirectional=True)
        self.pair = nn.Sequential(
            nn.Linear(4 * hidden + 2, hidden), nn.ReLU(), nn.Linear(hidden, hidden)
        )
        self.q_enc = nn.GRU(d_model, hidden // 2, batch_first=True, bidirectional=True)
        self.ctx_proj = nn.Linear(2 * hidden, hidden)
        self.dec = nn.GRUCell(d_model + hidden, hidden)
        self.att = nn.Linear(hidden, hidden, bias=False)
        self.out = nn.Linear(2 * hidden, N_VALS + 1)
        self.hidden = hidden
        self.d_model = d_model
        self.PAD = N_VALS
        self.EOS = N_VALS

    def architecture_report(self) -> dict:
        n_params = sum(p.numel() for p in self.parameters())
        return {
            "name": "SupportConditionedTransducer",
            "d_model": self.d_model,
            "hidden": self.hidden,
            "parameter_count": int(n_params),
            "uses_task_id": False,
            "inference_inputs": ["support_pairs", "query"],
            "forward_signature": str(inspect.signature(self.predict)),
        }

    def embed_seq(self, seqs: list[list[int]]):
        batch = len(seqs)
        clipped = [list(seq)[:POS_MAX] for seq in seqs]
        length = max(1, max((len(s) for s in clipped), default=1))
        ids = torch.full((batch, length), self.PAD, dtype=torch.long)
        lens = []
        for i, seq in enumerate(clipped):
            lens.append(max(len(seq), 1))
            for j, value in enumerate(seq):
                ids[i, j] = clip_token(int(value))
        pos = torch.arange(length)[None].expand(batch, length)
        return self.val_emb(ids) + self.pos_emb(pos), torch.tensor(lens)

    def encode(self, gru: nn.GRU, seqs: list[list[int]]):
        embedded, lens = self.embed_seq(seqs)
        outputs, _ = gru(embedded)
        mask = (torch.arange(outputs.shape[1])[None] < lens[:, None]).float()[..., None]
        mean = (outputs * mask).sum(1) / mask.sum(1)
        return outputs, mask, mean

    def task_context(self, support: Sequence[Example] | Sequence[tuple[list[int], list[int]]]):
        pairs = []
        for item in support:
            if isinstance(item, Example):
                dsl = infer_dsl(item.inputs)
                pairs.append((encode_value(item.inputs, dsl), encode_value(item.outputs, dsl)))
            else:
                dsl = infer_dsl(item[0])
                pairs.append((encode_value(item[0], dsl), encode_value(item[1], dsl)))
        xs = [x for x, _ in pairs]
        ys = [y for _, y in pairs]
        _, _, mx = self.encode(self.enc, [list(reversed(x)) for x in xs])
        _, _, my = self.encode(self.enc, [list(reversed(y)) for y in ys])
        lens = torch.tensor([[len(x) / 10, len(y) / 10] for x, y in pairs])
        encoded = self.pair(torch.cat([mx, my, mx * my, my - mx, lens], -1))
        return encoded.mean(0, keepdim=True)

    def forward_batch(self, contexts, queries, targets=None, max_steps=LMAX_OUT + 1):
        query_out, query_mask, query_mean = self.encode(
            self.q_enc, [list(reversed(q)) for q in queries]
        )
        batch = len(queries)
        hidden = torch.tanh(self.ctx_proj(torch.cat([contexts, query_mean], -1)))
        inp = torch.full((batch,), self.EOS, dtype=torch.long)
        logits_all = []
        keys = self.att(query_out)
        for t in range(max_steps):
            embedded = self.val_emb(inp)
            hidden = self.dec(torch.cat([embedded, contexts], -1), hidden)
            scores = (keys * hidden[:, None]).sum(-1) + (query_mask[..., 0] - 1) * 1e9
            attn = torch.softmax(scores, -1)
            ctx = (attn[..., None] * query_out).sum(1)
            logits = self.out(torch.cat([hidden, ctx], -1))
            logits_all.append(logits)
            if targets is not None:
                nxt = []
                for target in targets:
                    rev = list(reversed(target))
                    nxt.append(clip_token(rev[t]) if t < len(rev) else self.EOS)
                inp = torch.tensor(nxt)
            else:
                inp = logits.argmax(-1)
        return torch.stack(logits_all, 1)

    def predict(
        self,
        support: Sequence[Example],
        queries: Sequence[Sequence[int]],
    ) -> list[list[int]]:
        """Predict query outputs from support pairs. No task-id argument exists."""
        self.eval()
        with torch.no_grad():
            context = self.task_context(support).expand(len(queries), -1)
            dsl = None
            if support:
                first = support[0]
                sample = first.inputs if isinstance(first, Example) else first[0]
                dsl = infer_dsl(sample)
            encoded_queries = [encode_value(q, dsl) for q in queries]
            logits = self.forward_batch(context, encoded_queries, None)
        preds = []
        if support:
            first = support[0]
            sample = first.inputs if isinstance(first, Example) else first[0]
            dsl = infer_dsl(sample)
        else:
            dsl = "lists"
        for row in logits.argmax(-1).tolist():
            out = []
            for tok in row:
                if tok == self.EOS:
                    break
                out.append(tok - VALUE_OFFSET)
            decoded_tokens = list(reversed(out))
            preds.append(decode_value(decoded_tokens, dsl or "lists"))
        return preds


def _assert_no_task_id_in_predict() -> None:
    params = inspect.signature(SupportConditionedTransducer.predict).parameters
    forbidden = {"task_id", "tid", "task", "task_index"}
    leaked = forbidden.intersection(params)
    if leaked:
        raise RuntimeError(f"A4 predict() exposes task identity parameters: {leaked}")


_assert_no_task_id_in_predict()


def _loo_instances(tasks: Sequence[Task], rng: random.Random, augment: int = 4):
    instances = []
    for task in tasks:
        support = task.support
        for k in range(len(support)):
            held = support[k]
            others = [support[j] for j in range(len(support)) if j != k]
            dsl = getattr(task, "dsl", "lists")
            query = encode_value(held.inputs, dsl)[:LMAX_OUT]
            target = encode_value(held.outputs, dsl)[:LMAX_OUT]
            instances.append((others, query, target))
            for _ in range(max(0, augment // 4)):
                shuffled = list(others)
                rng.shuffle(shuffled)
                instances.append((shuffled, query, target))
    return instances


@dataclass
class NeuralRunReport:
    architecture: dict
    train_compute: dict
    inference_compute: dict
    records: list[dict]


def train_transducer(
    model: SupportConditionedTransducer,
    meta_train_tasks: Sequence[Task],
    epochs: int,
    lr: float,
    seed: int,
    guard: LeakageGuard | None = None,
) -> dict:
    if any(task.split != "meta_train" for task in meta_train_tasks):
        raise ValueError("A4 may train only on meta-training tasks")
    if guard is not None:
        for task in meta_train_tasks:
            guard.assert_examples_allowed(task.support, context="a4_train.support")
            guard.assert_no_final_eval_fields(
                task.public_view(), context="a4_train.public_view"
            )
    rng = random.Random(seed)
    torch.manual_seed(seed)
    instances = _loo_instances(meta_train_tasks, rng)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    model.train()
    steps = 0
    for _ in range(epochs):
        order = list(range(len(instances)))
        rng.shuffle(order)
        for b0 in range(0, len(order), 16):
            batch = [instances[i] for i in order[b0 : b0 + 16]]
            context = torch.cat([model.task_context(support) for support, _, _ in batch], 0)
            logits = model.forward_batch(
                context, [query for _, query, _ in batch], [target for _, _, target in batch]
            )
            packed = []
            max_len = int(logits.shape[1])
            for _, _, target in batch:
                rev = list(reversed(target))[: max_len - 1]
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
    return {
        "epochs": epochs,
        "optimizer_steps": steps,
        "n_instances": len(instances),
        "n_tasks": len(meta_train_tasks),
        "lr": lr,
        "seed": seed,
    }


def evaluate_transducer_on_tasks(
    model: SupportConditionedTransducer,
    tasks: Sequence[Task],
    guard: LeakageGuard | None = None,
) -> tuple[list[dict], int]:
    records = []
    neural_evals = 0
    for task in tasks:
        view = task.public_view()
        if guard is not None:
            guard.assert_examples_allowed(view.support, context="a4_infer.support")
        queries_id = [ex.inputs for ex in task.id_test]
        queries_ood = [ex.inputs for ex in task.ood_test]
        pred_id = model.predict(view.support, queries_id)
        pred_ood = model.predict(view.support, queries_ood)
        neural_evals += len(queries_id) + len(queries_ood)
        id_metrics = evaluate_predictions(pred_id, task.id_test)
        ood_metrics = evaluate_predictions(pred_ood, task.ood_test)
        records.append(
            {
                "task_id": task.task_id,
                "arm": "A4",
                "seed": task.seed,
                "candidate_evaluations": 0,
                "unique_states": 0,
                "duplicates_removed": 0,
                "selected_program": None,
                "support_exact": False,
                "validation_exact": False,
                "id_exact": bool(id_metrics["all_exact"]),
                "ood_exact": bool(ood_metrics["all_exact"]),
                "elapsed_ms": 0.0,
                "id_example_exact": id_metrics["example_exact"],
                "ood_example_exact": ood_metrics["example_exact"],
            }
        )
    return records, neural_evals


def run_a4(
    meta_train_tasks: Sequence[Task],
    eval_tasks: Sequence[Task],
    epochs: int,
    lr: float,
    seed: int,
    d_model: int = 32,
    hidden: int = 64,
    guard: LeakageGuard | None = None,
) -> NeuralRunReport:
    model = SupportConditionedTransducer(d_model=d_model, hidden=hidden)
    train_compute = train_transducer(
        model, meta_train_tasks, epochs=epochs, lr=lr, seed=seed, guard=guard
    )
    records, neural_evals = evaluate_transducer_on_tasks(model, eval_tasks, guard=guard)
    return NeuralRunReport(
        architecture=model.architecture_report(),
        train_compute=train_compute,
        inference_compute={"neural_evals": neural_evals, "n_tasks": len(eval_tasks)},
        records=records,
    )
