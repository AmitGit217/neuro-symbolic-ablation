#!/usr/bin/env python3
"""
Unified Neuro-Symbolic Brain ablation (unified-brain-v1).

Question: does combining a neural "intuition" guide with a discrete program-library
synthesizer (partial-credit scoring, library compression, and "daydreaming" synthetic
fantasy training) beat each component alone on compositional list-transformation tasks?

Arms (identical tasks, examples, evaluation and per-task evaluation budget B):
  1. Pure Neural Net            - conditional neural list transducer (GRU encoder-decoder + attention),
                                  in-context task specification from the 4 train examples; trained
                                  sequentially across waves (replay variant reported as a control).
  2. Pure Discrete Search       - uninformed BFS, uniform primitive order, exact-match only.
  3. Search + Partial + Library - best-first search on continuous partial credit + sleep-phase
                                  library compression (frequent 2-op fragments -> macros).
  4. Unified Brain              - Arm 3 + neural intuition guide trained ONLY on real solved tasks
                                  from previous waves (wake-sleep).
  5. Unified + Daydreaming      - Arm 4 + sleep-phase daydreams: random programs sampled from the
                                  current library, executed on random inputs, used as extra
                                  intuition-training data (incl. an initial sleep before Wave 1).

No external LLMs. No hand-coded answers. Search only ever sees the 4 TRAIN examples of a task;
held-out ID/OOD examples are used only for evaluation. Hyperparameters are selected on disjoint
tuning seeds (100, 101) that share no task set with the evaluation seeds 0..4.

Run: python experiment.py
"""
import itertools, json, math, os, platform, random, time, heapq
from collections import Counter, defaultdict
from multiprocessing import Pool

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.set_num_threads(1)

OUT = os.path.dirname(os.path.abspath(__file__))
EVAL_SEEDS = [0, 1, 2, 3, 4]
TUNE_SEEDS = [100, 101]
B_BUDGET = 2000
MAX_SYN_DEPTH = 6          # max program length (in library symbols) explored by search
CAP = 400                  # tasks whose probe outputs exceed |400| are excluded (bounded magnitudes)
VALUE_OFFSET = 450         # neural output classes: values -450..450 (+ EOS)
N_VALS = 901
LMAX_OUT = 16
COUNTS = {1: 12, 2: 20, 3: 20, 4: 20}   # 72 tasks
WAVES = {1: [1, 2], 2: [3], 3: [4]}

# ----------------------------------------------------------------------------- DSL
def p_add1(x): return [v + 1 for v in x]
def p_sub1(x): return [v - 1 for v in x]
def p_mul2(x): return [v * 2 for v in x]
def p_neg(x): return [-v for v in x]
def p_abs(x): return [abs(v) for v in x]
def p_sq(x): return [v * v for v in x]
def p_rev(x): return x[::-1]
def p_sorta(x): return sorted(x)
def p_sortd(x): return sorted(x, reverse=True)
def p_dropf(x): return x[1:]
def p_dropl(x): return x[:-1]
def p_fpos(x): return [v for v in x if v > 0]
def p_feven(x): return [v for v in x if v % 2 == 0]
def p_cumsum(x):
    o, s = [], 0
    for v in x:
        s += v
        o.append(s)
    return o
def p_diff(x): return [x[i + 1] - x[i] for i in range(len(x) - 1)]
def p_dedup(x):
    o = []
    for v in x:
        if not o or o[-1] != v:
            o.append(v)
    return o

BASE = {
    "add1": p_add1, "sub1": p_sub1, "mul2": p_mul2, "neg": p_neg, "abs": p_abs, "sq": p_sq,
    "reverse": p_rev, "sort_asc": p_sorta, "sort_desc": p_sortd, "drop_first": p_dropf,
    "drop_last": p_dropl, "filter_pos": p_fpos, "filter_even": p_feven, "cumsum": p_cumsum,
    "diff": p_diff, "dedup": p_dedup,
}
BASE_NAMES = list(BASE)
BID = {n: i for i, n in enumerate(BASE_NAMES)}

def run_base(prog, x):
    for n in prog:
        x = BASE[n](x)
    return x

class Library:
    """Base primitives + compressed macros (each macro = a sequence of base primitives)."""
    def __init__(self):
        self.syms = [(n,) for n in BASE_NAMES]      # expansion of each symbol
        self.names = list(BASE_NAMES)
        self.macros = []                            # list of dicts
    def add_macro(self, expansion, origin):
        name = "M[" + ">".join(expansion) + "]"
        if name in self.names:
            return None
        self.syms.append(tuple(expansion))
        self.names.append(name)
        self.macros.append({"name": name, "expansion": list(expansion), **origin})
        return name
    def run(self, prog, x):
        # prog: tuple of symbol indices
        for s in prog:
            for b in self.syms[s]:
                x = BASE[b](x)
        return x
    def expand(self, prog):
        out = []
        for s in prog:
            out.extend(self.syms[s])
        return out
    def sym_index(self, name):
        return self.names.index(name)

# ----------------------------------------------------------------------------- task generation
def make_probes():
    rng = random.Random(0)
    probes = []
    while len(probes) < 60:
        i = len(probes)
        L = rng.randint(4, 7) if i < 40 else rng.randint(9, 14)
        R = 5 if i < 40 else 20
        x = [rng.randint(-R, R) for _ in range(L)]
        if any(v > 0 for v in x) and any(v < 0 for v in x) and any(v % 2 == 0 for v in x):
            probes.append(x)
    return probes

PROBES = make_probes()

def signature(base_prog):
    return tuple(tuple(run_base(base_prog, list(x))) for x in PROBES)

def build_universe():
    sigs = defaultdict(list)
    for d in range(1, 5):
        for prog in itertools.product(BASE_NAMES, repeat=d):
            s = signature(prog)
            if any(len(o) == 0 for o in s):
                continue
            if any(abs(a) > CAP for o in s for a in o):
                continue
            sigs[s].append(prog)
    universe = {}
    for s, progs in sigs.items():
        md = min(len(p) for p in progs)
        universe[s] = {"min_depth": md, "min_progs": sorted(p for p in progs if len(p) == md)}
    return universe

IDIOMS = [("filter_pos", "sort_asc"), ("reverse", "cumsum"), ("abs", "mul2"),
          ("filter_even", "reverse"), ("sort_asc", "diff"), ("dedup", "sort_desc"),
          ("drop_first", "cumsum"), ("filter_pos", "reverse"), ("sq", "sort_desc")]

def contains_idiom(progs):
    for p in progs:
        pairs = [(p[i], p[i + 1]) for i in range(len(p) - 1)]
        if any(idm in pairs for idm in IDIOMS):
            return True
    return False

def gen_examples(canon, rng, n, L_range, R, avoid):
    out, tries = [], 0
    seen = set(avoid)
    while len(out) < n and tries < 5000:
        tries += 1
        L = rng.randint(*L_range)
        x = [rng.randint(-R, R) for _ in range(L)]
        if tuple(x) in seen:
            continue
        y = run_base(canon, list(x))
        if len(y) == 0 or any(abs(a) > CAP for a in y):
            continue
        seen.add(tuple(x))
        out.append((x, y))
    return out if len(out) == n else None

def build_tasks(seed, universe):
    rng = random.Random(seed * 7919 + 13)
    by_depth = defaultdict(list)
    for s, info in universe.items():
        by_depth[info["min_depth"]].append(s)
    for d in by_depth:
        by_depth[d].sort()   # deterministic order before seeded shuffle
    chosen = []
    # depth 1
    d1 = list(by_depth[1]); rng.shuffle(d1)
    chosen += [(s, 1) for s in d1[:COUNTS[1]]]
    # depth 2: include idiom tasks (>=6 of the 9 idioms) + random others
    idiom_sigs = []
    for idm in IDIOMS:
        s = signature(idm)
        if s in universe and universe[s]["min_depth"] == 2:
            idiom_sigs.append(s)
    rng.shuffle(idiom_sigs)
    n_idm = rng.randint(6, len(idiom_sigs))
    d2 = idiom_sigs[:n_idm]
    rest = [s for s in by_depth[2] if s not in d2]; rng.shuffle(rest)
    d2 += rest[:COUNTS[2] - len(d2)]
    chosen += [(s, 2) for s in d2]
    # depth 3 / 4: ~60% tasks whose minimal programs contain a recurring idiom, rest random
    for d in (3, 4):
        pool = list(by_depth[d]); rng.shuffle(pool)
        with_i = [s for s in pool if contains_idiom(universe[s]["min_progs"])]
        without = [s for s in pool if not contains_idiom(universe[s]["min_progs"])]
        k = int(round(0.6 * COUNTS[d]))
        sel = with_i[:k] + without[:COUNTS[d] - k]
        chosen += [(s, d) for s in sel]
    tasks = []
    for idx, (s, d) in enumerate(chosen):
        canon = universe[s]["min_progs"][0]
        for attempt in range(50):
            tr = gen_examples(canon, rng, 4, (4, 6), 5, set())
            if tr is None: continue
            av = {tuple(x) for x, _ in tr}
            idt = gen_examples(canon, rng, 4, (4, 6), 5, av)
            if idt is None: continue
            av |= {tuple(x) for x, _ in idt}
            ood = gen_examples(canon, rng, 4, (10, 14), 20, av)
            if ood is None: continue
            break
        tasks.append({"id": idx, "depth": d, "wave": 1 if d <= 2 else (2 if d == 3 else 3),
                      "canon": list(canon), "min_progs": [list(p) for p in universe[s]["min_progs"]],
                      "contains_idiom": contains_idiom(universe[s]["min_progs"]),
                      "train": tr, "id_test": idt, "ood_test": ood})
    return tasks

# ----------------------------------------------------------------------------- evaluation helpers
def exact_and_elem(pred, true):
    ex = int(list(pred) == list(true))
    n = max(len(pred), len(true), 1)
    c = sum(1 for i in range(min(len(pred), len(true))) if pred[i] == true[i])
    return ex, c / n

def eval_program(lib, prog, examples):
    exs, els = [], []
    for x, y in examples:
        try:
            p = lib.run(prog, list(x))
        except Exception:
            p = []
        e, el = exact_and_elem(p, y)
        exs.append(e); els.append(el)
    return float(np.mean(exs)), float(np.mean(els)), all(exs)

# ----------------------------------------------------------------------------- partial credit
def list_sim(a, b):
    if a == b:
        return 1.0
    la, lb = len(a), len(b)
    len_s = 1 - abs(la - lb) / max(la, lb, 1)
    m = min(la, lb)
    pos = (sum(1.0 / (1.0 + abs(a[i] - b[i])) for i in range(m)) / m) if m else 0.0
    ca, cb = Counter(a), Counter(b)
    inter = sum((ca & cb).values()); union = sum((ca | cb).values())
    jac = inter / union if union else 1.0
    return 0.25 * len_s + 0.40 * pos + 0.35 * jac

def partial_score(outs, targets):
    return float(np.mean([list_sim(list(o), list(t)) for o, t in zip(outs, targets)]))

# ----------------------------------------------------------------------------- search
def search_bfs(lib, task, budget):
    """Arm 2: uninformed BFS in fixed primitive order, binary exact match on train examples."""
    ins = [x for x, _ in task["train"]]; tg = [y for _, y in task["train"]]
    n = len(lib.names)
    evals = 0
    frontier = [((), [list(x) for x in ins])]
    for depth in range(1, MAX_SYN_DEPTH + 1):
        new_frontier = []
        for prog, outs in frontier:
            for s in range(n):
                if evals >= budget:
                    return None, evals
                child = prog + (s,)
                couts = []
                for o in outs:
                    v = o
                    for b in lib.syms[s]:
                        v = BASE[b](v)
                    couts.append(v)
                evals += 1
                if all(list(a) == list(b) for a, b in zip(couts, tg)):
                    return child, evals
                new_frontier.append((child, couts))
        frontier = new_frontier
    return None, evals

def search_best_first(lib, task, budget, logp=None, lam=0.0):
    """Arms 3-5: best-first search. Priority of a candidate = partial credit of its PARENT
    + lam * log p(symbol | task[, prefix]) from the neural guide (lam=0 -> uniform prior).
    Ties broken by insertion order (deterministic). Every candidate evaluation counts 1."""
    ins = [x for x, _ in task["train"]]; tg = [y for _, y in task["train"]]
    n = len(lib.names)
    evals = 0
    cnt = itertools.count()
    root_outs = [list(x) for x in ins]
    heap = []
    root_lp = logp(()) if logp is not None else None
    for s in range(n):
        pr = 0.0 + (lam * float(root_lp[s]) if root_lp is not None else 0.0)
        heapq.heappush(heap, (-pr, next(cnt), (), s, root_outs))
    while heap and evals < budget:
        _, _, parent, s, pouts = heapq.heappop(heap)
        child = parent + (s,)
        couts = []
        for o in pouts:
            v = o
            for b in lib.syms[s]:
                v = BASE[b](v)
            couts.append(v)
        evals += 1
        if all(list(a) == list(b) for a, b in zip(couts, tg)):
            return child, evals
        if len(child) >= MAX_SYN_DEPTH:
            continue
        sc = partial_score(couts, tg)
        lp = logp(child) if logp is not None else None
        for s2 in range(n):
            pr = sc + (lam * float(lp[s2]) if lp is not None else 0.0)
            heapq.heappush(heap, (-pr, next(cnt), child, s2, couts))
    return None, evals

# ----------------------------------------------------------------------------- library compression (sleep)
def compress_library(lib, solved_programs, wave, top_k=3, max_macros=9):
    """Mine frequent adjacent symbol pairs in solutions found during the last wave (train-example
    solutions only) and add the top-k as new macros. Ties -> first seen order."""
    counts = Counter(); first = {}
    order = 0
    for prog in solved_programs:
        for i in range(len(prog) - 1):
            pair = (prog[i], prog[i + 1])
            counts[pair] += 1
            if pair not in first:
                first[pair] = order; order += 1
    ranked = sorted(counts, key=lambda p: (-counts[p], first[p]))
    added = []
    existing = set(lib.syms)
    for pair in ranked:
        if len(lib.macros) >= max_macros or len(added) >= top_k:
            break
        if counts[pair] < 2:
            break
        expansion = tuple(lib.syms[pair[0]]) + tuple(lib.syms[pair[1]])
        if expansion in existing or len(expansion) > 4:
            continue
        name = lib.add_macro(expansion, {"wave_created_after": wave, "count": counts[pair],
                                         "from_symbols": [lib.names[pair[0]], lib.names[pair[1]]]})
        if name:
            existing.add(expansion); added.append(name)
    return added

# ----------------------------------------------------------------------------- neural intuition guide
NFEAT_PAIR = 28

def _stats(x):
    if len(x) == 0:
        return [0.0] * 6
    a = np.asarray(x, dtype=np.float64)
    return [len(x), a.mean(), a.std(), a.min(), a.max(), np.median(a)]

def pair_features(x, y):
    f = []
    sx, sy = _stats(x), _stats(y)
    f += [sx[0] / 10, sx[1] / 10, sx[2] / 10, sx[3] / 20, sx[4] / 20, sx[5] / 10]
    f += [sy[0] / 10, sy[1] / 20, sy[2] / 20, sy[3] / 50, sy[4] / 50, sy[5] / 20]
    f.append(sy[0] / max(sx[0], 1))
    f.append(float(list(y) == sorted(y)))
    f.append(float(list(y) == sorted(y, reverse=True)))
    f.append(float(list(y) == list(x[::-1])))
    f.append(float(all(v > 0 for v in y)))
    f.append(float(all(v % 2 == 0 for v in y)))
    f.append(float(all(v >= 0 for v in y)))
    # multiset preservation / containment
    cx, cy = Counter(x), Counter(y)
    f.append(float(cx == cy))
    f.append(sum((cy - cx).values()) / max(len(y), 1))        # new values introduced
    f.append(sum((cx - cy).values()) / max(len(x), 1))        # values removed
    # elementwise relation when same length
    if len(x) == len(y) and len(x) > 0:
        d = np.asarray(y) - np.asarray(x)
        f.append(1.0); f.append(float(d.mean()) / 10); f.append(float(np.all(d == d[0])))
        with np.errstate(divide="ignore", invalid="ignore"):
            r = np.asarray(y) / np.where(np.asarray(x) == 0, np.nan, np.asarray(x))
        r = r[~np.isnan(r)]
        f.append(float(np.all(np.abs(r - 2) < 1e-9)) if len(r) else 0.0)
    else:
        f += [0.0, 0.0, 0.0, 0.0]
    f.append(len(set(y)) / max(len(y), 1))
    f.append(float(list(y) == list(itertools.accumulate(x))) if len(x) == len(y) else 0.0)
    assert len(f) == NFEAT_PAIR, len(f)
    return f

def task_features(examples):
    pf = np.array([pair_features(x, y) for x, y in examples], dtype=np.float32)
    return np.concatenate([pf.mean(0), pf.std(0)]).astype(np.float32)

FEAT_DIM = 2 * NFEAT_PAIR
MAX_PREFIX = 4

class Guide(nn.Module):
    """Prefix-conditioned intuition: P(next symbol | task features, previous symbols)."""
    def __init__(self, hidden=96):
        super().__init__()
        self.emb = nn.Embedding(len(BASE_NAMES) + 1, 12)   # base-primitive ids + START
        self.net = nn.Sequential(nn.Linear(FEAT_DIM + 2 * 12, hidden), nn.ReLU(),
                                 nn.Linear(hidden, hidden), nn.ReLU())
        self.base_head = nn.Linear(hidden, len(BASE_NAMES))
        self.macro_heads = nn.ModuleDict()   # added as macros are created
        self.macro_expansion_ids = {}
    def add_macro(self, name, expansion):
        h = nn.Linear(self.base_head.in_features, 1)
        with torch.no_grad():
            h.weight.copy_(self.base_head.weight[list(expansion[:1])].mean(0, keepdim=True))
            h.bias.zero_()
        self.macro_heads[name.replace(".", "_")] = h
        self.macro_expansion_ids[name] = list(expansion)
    def forward(self, feats, prev1, prev2, lib_names):
        e = torch.cat([self.emb(prev1), self.emb(prev2)], -1)
        h = self.net(torch.cat([feats, e], -1))
        logits_base = self.base_head(h)
        cols = []
        for nm in lib_names:
            if nm in BASE:
                cols.append(logits_base[:, BID[nm]:BID[nm] + 1])
            else:
                cols.append(self.macro_heads[nm.replace(".", "_")](h))
        return torch.log_softmax(torch.cat(cols, -1), -1)

START_TOK = len(BASE_NAMES)

def prefix_tokens(lib, prefix):
    exp = lib.expand(prefix)
    p1 = BID[exp[-1]] if len(exp) >= 1 else START_TOK
    p2 = BID[exp[-2]] if len(exp) >= 2 else START_TOK
    return p1, p2

def train_guide(guide, samples, epochs, lr=3e-3, seed=0):
    """samples: list of (features, lib_snapshot_names, prefix_tokens(p1,p2), target_name)."""
    if not samples:
        return
    torch.manual_seed(seed)
    # group by library snapshot (same output columns)
    groups = defaultdict(list)
    for s in samples:
        groups[tuple(s[1])].append(s)
    params = [p for p in guide.parameters() if p.requires_grad]
    opt = torch.optim.Adam(params, lr=lr)
    g = torch.Generator().manual_seed(seed)
    for ep in range(epochs):
        for key, ss in groups.items():
            idx = torch.randperm(len(ss), generator=g).tolist()
            for b0 in range(0, len(idx), 64):
                batch = [ss[i] for i in idx[b0:b0 + 64]]
                feats = torch.tensor(np.stack([b[0] for b in batch]))
                p1 = torch.tensor([b[2][0] for b in batch]); p2 = torch.tensor([b[2][1] for b in batch])
                tgt = torch.tensor([list(key).index(b[3]) for b in batch])
                lp = guide(feats, p1, p2, list(key))
                loss = F.nll_loss(lp, tgt)
                opt.zero_grad(); loss.backward(); opt.step()

def solution_samples(lib, feats, prog):
    names = list(lib.names)
    out = []
    for i, s in enumerate(prog):
        out.append((feats, names, prefix_tokens(lib, prog[:i]), lib.names[s]))
    return out

def make_logp(guide, lib, feats):
    cache = {}
    ft = torch.tensor(feats[None])
    names = list(lib.names)
    def logp(prefix):
        if prefix in cache:
            return cache[prefix]
        p1, p2 = prefix_tokens(lib, prefix)
        with torch.no_grad():
            lp = guide(ft, torch.tensor([p1]), torch.tensor([p2]), names)[0].numpy()
        cache[prefix] = lp
        return lp
    return logp

def daydream(lib, rng, n_programs):
    """Sample random programs from the current library, execute on random input lists (same
    input distribution family as task inputs), and return (features, program) pairs."""
    out = []
    tries = 0
    n = len(lib.names)
    while len(out) < n_programs and tries < n_programs * 20:
        tries += 1
        d = rng.randint(1, 4)
        prog = tuple(rng.randrange(n) for _ in range(d))
        exs = []
        for _ in range(4):
            for _t in range(20):
                if rng.random() < 0.75:
                    L = rng.randint(4, 6); R = 5
                else:
                    L = rng.randint(10, 14); R = 20
                x = [rng.randint(-R, R) for _ in range(L)]
                y = lib.run(prog, list(x))
                if len(y) > 0 and all(abs(a) <= CAP for a in y):
                    exs.append((x, y)); break
        if len(exs) < 4:
            continue
        # skip trivial identity behaviour
        if all(list(x) == list(y) for x, y in exs):
            continue
        out.append((task_features(exs), prog))
    return out

# ----------------------------------------------------------------------------- Arm 1: pure neural transducer
class Transducer(nn.Module):
    """Conditional list transducer. Task is specified in-context by its 4 train I/O pairs.
    Values are embedded as categorical tokens; inputs/outputs are reversed (standard seq2seq trick)."""
    def __init__(self, d=64, h=128):
        super().__init__()
        self.val_emb = nn.Embedding(N_VALS + 1, d)   # + PAD
        self.pos_emb = nn.Embedding(40, d)
        self.enc = nn.GRU(d, h // 2, batch_first=True, bidirectional=True)
        self.pair = nn.Sequential(nn.Linear(4 * h + 2, h), nn.ReLU(), nn.Linear(h, h))
        self.q_enc = nn.GRU(d, h // 2, batch_first=True, bidirectional=True)
        self.ctx_proj = nn.Linear(2 * h, h)
        self.dec = nn.GRUCell(d + h, h)
        self.att = nn.Linear(h, h, bias=False)
        self.out = nn.Linear(2 * h, N_VALS + 1)     # values + EOS
        self.h, self.d = h, d
        self.PAD = N_VALS
        self.EOS = N_VALS

    def embed_seq(self, seqs):
        B = len(seqs); L = max(1, max(len(s) for s in seqs))
        ids = torch.full((B, L), self.PAD, dtype=torch.long)
        lens = []
        for i, s in enumerate(seqs):
            lens.append(max(len(s), 1))
            for j, v in enumerate(s):
                ids[i, j] = int(v) + VALUE_OFFSET
        pos = torch.arange(L)[None].expand(B, L)
        return self.val_emb(ids) + self.pos_emb(pos), torch.tensor(lens)

    def encode(self, gru, seqs):
        e, lens = self.embed_seq(seqs)
        o, _ = gru(e)
        mask = (torch.arange(o.shape[1])[None] < lens[:, None]).float()[..., None]
        mean = (o * mask).sum(1) / mask.sum(1)
        return o, mask, mean

    def task_context(self, support):
        # support: list of 4 (x, y)
        xs = [x for x, _ in support]; ys = [y for _, y in support]
        _, _, mx = self.encode(self.enc, [list(reversed(x)) for x in xs])
        _, _, my = self.encode(self.enc, [list(reversed(y)) for y in ys])
        lens = torch.tensor([[len(x) / 10, len(y) / 10] for x, y in support])
        p = self.pair(torch.cat([mx, my, mx * my, my - mx, lens], -1))
        return p.mean(0, keepdim=True)   # (1, h)

    def forward_batch(self, contexts, queries, targets=None, max_steps=LMAX_OUT + 1):
        # contexts: (B, h); queries: list of lists; targets: list of lists (teacher forcing)
        qo, qmask, qmean = self.encode(self.q_enc, [list(reversed(q)) for q in queries])
        B = len(queries)
        h = torch.tanh(self.ctx_proj(torch.cat([contexts, qmean], -1)))
        inp = torch.full((B,), self.EOS, dtype=torch.long)
        logits_all = []
        keys = self.att(qo)
        for t in range(max_steps):
            e = self.val_emb(inp)
            h = self.dec(torch.cat([e, contexts], -1), h)
            scores = (keys * h[:, None]).sum(-1) + (qmask[..., 0] - 1) * 1e9
            a = torch.softmax(scores, -1)
            c = (a[..., None] * qo).sum(1)
            lg = self.out(torch.cat([h, c], -1))
            logits_all.append(lg)
            if targets is not None:
                nxt = []
                for i, tg in enumerate(targets):
                    rt = list(reversed(tg))
                    nxt.append(rt[t] + VALUE_OFFSET if t < len(rt) else self.EOS)
                inp = torch.tensor(nxt)
            else:
                inp = lg.argmax(-1)
                inp = torch.where(inp == self.EOS, torch.full_like(inp, self.EOS), inp)
        return torch.stack(logits_all, 1)   # (B, T, classes)

    def greedy(self, support, queries):
        self.eval()
        with torch.no_grad():
            ctx = self.task_context(support).expand(len(queries), -1)
            lg = self.forward_batch(ctx, queries, None)
        preds = []
        for row in lg.argmax(-1).tolist():
            out = []
            for tok in row:
                if tok == self.EOS:
                    break
                out.append(tok - VALUE_OFFSET)
            preds.append(list(reversed(out)))
        return preds

def neural_instances(tasks, rng, augment=24):
    """Leave-one-out over the 4 train examples: support = 3 other train pairs, target = held-out pair.
    Support order is permuted for augmentation only."""
    inst = []
    for t in tasks:
        tr = t["train"]
        for k in range(4):
            sup = [tr[j] for j in range(4) if j != k]
            inst.append((sup, tr[k][0], tr[k][1]))
            for _ in range(augment // 4):
                s2 = list(sup); rng.shuffle(s2)
                inst.append((s2, tr[k][0], tr[k][1]))
    return inst

def train_transducer(model, tasks, epochs, lr, seed, replay_tasks=None, augment=24):
    rng = random.Random(seed)
    torch.manual_seed(seed)
    inst = neural_instances(tasks, rng, augment)
    if replay_tasks:
        inst += neural_instances(replay_tasks, rng, augment)
    if not inst:
        return
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    model.train()
    for ep in range(epochs):
        order = list(range(len(inst))); rng.shuffle(order)
        for b0 in range(0, len(order), 32):
            batch = [inst[i] for i in order[b0:b0 + 32]]
            ctx = torch.cat([model.task_context(s) for s, _, _ in batch], 0)
            lg = model.forward_batch(ctx, [q for _, q, _ in batch], [y for _, _, y in batch])
            tg = []
            for _, _, y in batch:
                rt = list(reversed(y))
                tg.append([v + VALUE_OFFSET for v in rt] + [model.EOS] + [-100] * (lg.shape[1] - len(rt) - 1))
            loss = F.cross_entropy(lg.reshape(-1, lg.shape[-1]), torch.tensor(tg).reshape(-1), ignore_index=-100)
            opt.zero_grad(); loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

def eval_transducer(model, task):
    res = {}
    for split in ("id_test", "ood_test"):
        ex = task[split]
        preds = model.greedy(task["train"], [x for x, _ in ex])
        e, el = [], []
        for p, (_, y) in zip(preds, ex):
            a, b = exact_and_elem(p, y); e.append(a); el.append(b)
        res[split] = {"example_exact": float(np.mean(e)), "element": float(np.mean(el)), "task_solved": bool(all(e))}
    return res


# ----------------------------------------------------------------------------- best-first search (child-scored partial credit + depth penalty)
def search_best_first(lib, task, budget, logp=None, lam=0.0, depth_pen=0.1):
    """Arms 3-5. Candidates are evaluated WHEN GENERATED (so each evaluation counts once toward B)
    and scored by their own partial credit on the 4 train examples.
    priority = partial_credit(candidate) - depth_pen * len(candidate) + lam * log p(last symbol | task, prefix).
    lam = 0 -> uniform prior (Arm 3). Ties broken by insertion order (deterministic)."""
    tg = [y for _, y in task["train"]]
    n = len(lib.names)
    evals = 0
    cnt = itertools.count()
    heap = []

    def expand(prefix, pouts):
        nonlocal evals
        lp = logp(prefix) if (logp is not None and lam != 0.0) else None
        for s in range(n):
            if evals >= budget:
                return None
            child = prefix + (s,)
            couts = []
            for o in pouts:
                v = o
                for b in lib.syms[s]:
                    v = BASE[b](v)
                couts.append(v)
            evals += 1
            if all(list(a) == list(b) for a, b in zip(couts, tg)):
                return child
            if len(child) < MAX_SYN_DEPTH:
                pr = partial_score(couts, tg) - depth_pen * len(child) + (lam * float(lp[s]) if lp is not None else 0.0)
                heapq.heappush(heap, (-pr, next(cnt), child, couts))
        return None

    hit = expand((), [list(x) for x, _ in task["train"]])
    if hit is not None:
        return hit, evals
    while heap and evals < budget:
        _, _, prog, outs = heapq.heappop(heap)
        hit = expand(prog, outs)
        if hit is not None:
            return hit, evals
    return None, evals

# ----------------------------------------------------------------------------- Arm 1: task-conditioned neural transducer
class TaskNet(nn.Module):
    """Pure neural list transducer with a learned task embedding per task (task identity given,
    which favours the neural arm). Bi-directional GRU encoder over reversed inputs, attentive GRU decoder."""
    def __init__(s, n_tasks, d=48, h=128, dt=48):
        super().__init__()
        s.val = nn.Embedding(N_VALS + 1, d); s.pos = nn.Embedding(40, d)
        s.temb = nn.Embedding(n_tasks, dt)
        s.enc = nn.GRU(d, h // 2, batch_first=True, bidirectional=True)
        s.dec = nn.GRUCell(d + dt, h)
        s.att_k = nn.Linear(h, h, bias=False); s.att_q = nn.Linear(h + dt, h, bias=False)
        s.init = nn.Linear(h + dt, h)
        s.out = nn.Linear(2 * h + dt, N_VALS + 1)
        s.PAD = N_VALS; s.EOS = N_VALS; s.h = h

    def encode(s, seqs):
        B = len(seqs); L = max(len(q) for q in seqs)
        ids = torch.full((B, L), s.PAD, dtype=torch.long)
        for i, q in enumerate(seqs):
            for j, v in enumerate(q):
                ids[i, j] = v + VALUE_OFFSET
        e = s.val(ids) + s.pos(torch.arange(L)[None])
        o, _ = s.enc(e)
        lens = torch.tensor([len(q) for q in seqs])
        mask = (torch.arange(L)[None] < lens[:, None])
        return o, mask

    def fwd(s, tids, queries, targets=None, max_steps=LMAX_OUT + 1):
        qo, mask = s.encode([list(reversed(q)) for q in queries])
        te = s.temb(tids)
        pooled = (qo * mask[..., None]).sum(1) / mask.sum(1, keepdim=True)
        h = torch.tanh(s.init(torch.cat([pooled, te], -1)))
        keys = s.att_k(qo)
        inp = torch.full((len(queries),), s.EOS, dtype=torch.long)
        outs = []
        for t in range(max_steps):
            h = s.dec(torch.cat([s.val(inp), te], -1), h)
            q = s.att_q(torch.cat([h, te], -1))
            sc = (keys * q[:, None]).sum(-1) + (~mask) * (-1e9)
            c = (torch.softmax(sc, -1)[..., None] * qo).sum(1)
            lg = s.out(torch.cat([h, c, te], -1)); outs.append(lg)
            inp = torch.tensor([list(reversed(y))[t] + VALUE_OFFSET if t < len(y) else s.EOS for y in targets]) if targets is not None else lg.argmax(-1)
        return torch.stack(outs, 1)

    def greedy(s, tid, queries):
        s.eval()
        with torch.no_grad():
            lg = s.fwd(torch.full((len(queries),), tid, dtype=torch.long), queries)
        preds = []
        for row in lg.argmax(-1).tolist():
            o = []
            for tok in row:
                if tok == s.EOS:
                    break
                o.append(tok - VALUE_OFFSET)
            preds.append(o[::-1])
        return preds

def train_tasknet(m, data, epochs, lr, seed):
    rng = random.Random(seed)
    opt = torch.optim.Adam(m.parameters(), lr=lr)
    m.train()
    for ep in range(epochs):
        order = list(range(len(data))); rng.shuffle(order)
        for b in range(0, len(order), 32):
            batch = [data[i] for i in order[b:b + 32]]
            tids = torch.tensor([d_[0] for d_ in batch])
            tg = [d_[2] for d_ in batch]
            lg = m.fwd(tids, [d_[1] for d_ in batch], tg)
            Tt = []
            for y in tg:
                rt = list(reversed(y)); Tt.append([v + VALUE_OFFSET for v in rt] + [m.EOS] + [-100] * (lg.shape[1] - len(rt) - 1))
            loss = F.cross_entropy(lg.reshape(-1, lg.shape[-1]), torch.tensor(Tt).reshape(-1), ignore_index=-100)
            opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step()

def eval_tasknet(m, task, tid):
    res = {}
    for split in ("train", "id_test", "ood_test"):
        ex = task[split]
        preds = m.greedy(tid, [x for x, _ in ex])
        e, el = [], []
        for p, (_, y) in zip(preds, ex):
            a, b = exact_and_elem(p, y); e.append(a); el.append(b)
        res[split] = {"example_exact": float(np.mean(e)), "element": float(np.mean(el)), "task_solved": bool(all(e))}
    return res

def run_arm1(tasks, seed, hp, replay=False):
    torch.manual_seed(seed)
    tid = {t["id"]: i for i, t in enumerate(tasks)}
    m = TaskNet(len(tasks))
    out = {}
    seen = []
    times = {}
    for wave in (1, 2, 3):
        wt = [t for t in tasks if t["wave"] == wave]
        data = [(tid[t["id"]], x, y) for t in wt for x, y in t["train"]]
        if replay:
            data += [(tid[t["id"]], x, y) for t in seen for x, y in t["train"]]
        t0 = time.time()
        train_tasknet(m, data, hp["nn_epochs"], hp["nn_lr"], seed * 10 + wave)
        times[wave] = (time.time() - t0) / max(len(wt), 1)
        seen += wt
        t1 = time.time()
        for t in wt:
            out[(wave, t["id"])] = eval_tasknet(m, t, tid[t["id"]])
        times[wave] += (time.time() - t1) / max(len(wt), 1)
        if wave == 3:
            out["wave1_after_wave3"] = {t["id"]: eval_tasknet(m, t, tid[t["id"]]) for t in tasks if t["wave"] == 1}
    return out, times

# ----------------------------------------------------------------------------- symbolic arms
def run_symbolic_arm(arm, tasks, seed, hp):
    lib = Library()
    guide = None
    guided = arm in (4, 5)
    if guided:
        torch.manual_seed(seed + 1000)
        guide = Guide()
    dreams_rng = random.Random(seed * 31 + 7)
    records = {}
    discovered = []
    guide_trained = False
    real_samples = []      # accumulated (features, snapshot names, prefix toks, target) from real solved tasks
    dream_samples = []
    if arm == 5:
        dd = daydream(lib, dreams_rng, hp["n_dreams"])
        for feats, prog in dd:
            dream_samples += solution_samples(lib, feats, prog)
        train_guide(guide, dream_samples, hp["guide_epochs"], seed=seed)
        guide_trained = True
    solved_prev_waves = []
    for wave in (1, 2, 3):
        wt = [t for t in tasks if t["wave"] == wave]
        solved_this_wave = []
        for t in wt:
            feats = task_features(t["train"]) if guided else None
            t0 = time.time()
            if arm == 2:
                prog, ev = search_bfs(lib, t, B_BUDGET)
            else:
                use_guide = guided and guide_trained
                lp = make_logp(guide, lib, feats) if use_guide else None
                prog, ev = search_best_first(lib, t, B_BUDGET, lp, hp["lam"] if use_guide else 0.0, hp["depth_pen"])
            dt = time.time() - t0
            rec = {"evals": ev, "time": dt, "found_train_fit": prog is not None,
                   "program": [lib.names[s] for s in prog] if prog is not None else None,
                   "expanded": lib.expand(prog) if prog is not None else None,
                   "lib_size": len(lib.names)}
            if prog is not None:
                ie, iel, iok = eval_program(lib, prog, t["id_test"])
                oe, oel, ook = eval_program(lib, prog, t["ood_test"])
            else:
                ie, iel, iok, oe, oel, ook = 0.0, 0.0, False, 0.0, 0.0, False
            rec.update({"id_example_exact": ie, "id_element": iel, "solved": bool(iok),
                        "ood_example_exact": oe, "ood_element": oel, "ood_task_solved": bool(ook)})
            records[t["id"]] = rec
            if prog is not None:
                solved_this_wave.append((t, prog, feats))
        # ---------------- sleep
        if arm >= 3 and wave < 3:
            added = compress_library(lib, [p for _, p, _ in solved_this_wave], wave)
            discovered.append({"after_wave": wave, "added": added})
        if guided and wave < 3:
            for t, prog, feats in solved_this_wave:
                f = feats if feats is not None else task_features(t["train"])
                real_samples.append((lib, f, prog))
            samples = []
            for lb, f, prog in real_samples:
                # re-express samples in CURRENT library names for the prefix; targets keep original symbol names
                samples += solution_samples(lb, f, prog)
            if arm == 5:
                # new macros: make sure guide has heads for them
                pass
            for mc in lib.macros:
                key = mc["name"].replace(".", "_")
                if key not in guide.macro_heads:
                    guide.add_macro(mc["name"], tuple(BID[b] for b in mc["expansion"]))
            if arm == 5:
                dd = daydream(lib, dreams_rng, hp["n_dreams"])
                for feats, prog in dd:
                    dream_samples += solution_samples(lib, feats, prog)
            train_set = samples + (dream_samples if arm == 5 else [])
            if train_set:
                torch.manual_seed(seed + 2000 + wave)
                guide = Guide()
                for mc in lib.macros:
                    guide.add_macro(mc["name"], tuple(BID[b] for b in mc["expansion"]))
                train_guide(guide, train_set, hp["guide_epochs"], seed=seed + wave)
                guide_trained = True
    # re-evaluate wave-1 solutions after wave 3 (stored programs; library additions never change old symbols)
    for t in tasks:
        if t["wave"] == 1:
            rec = records[t["id"]]
            if rec["program"] is not None:
                prog = tuple(lib.sym_index(n) for n in rec["program"])
                _, _, ok = eval_program(lib, prog, t["id_test"])
                rec["solved_after_wave3"] = bool(ok)
            else:
                rec["solved_after_wave3"] = False
    return records, discovered, lib

# ----------------------------------------------------------------------------- metrics
def summarize_symbolic(tasks, records):
    by_id = {t["id"]: t for t in tasks}
    m = {}
    for d in (1, 2, 3, 4):
        ts = [t for t in tasks if t["depth"] == d]
        m[f"solve_depth{d}"] = 100 * np.mean([records[t["id"]]["solved"] for t in ts])
    m["solve_overall"] = 100 * np.mean([records[t["id"]]["solved"] for t in tasks])
    m["ood_task_exact"] = 100 * np.mean([records[t["id"]]["ood_task_solved"] for t in tasks])
    m["ood_example_exact"] = 100 * np.mean([records[t["id"]]["ood_example_exact"] for t in tasks])
    m["ood_element"] = 100 * np.mean([records[t["id"]]["ood_element"] for t in tasks])
    m["id_example_exact"] = 100 * np.mean([records[t["id"]]["id_example_exact"] for t in tasks])
    m["id_element"] = 100 * np.mean([records[t["id"]]["id_element"] for t in tasks])
    w1 = [t for t in tasks if t["wave"] == 1]
    a = 100 * np.mean([records[t["id"]]["solved"] for t in w1])
    b = 100 * np.mean([records[t["id"]]["solved_after_wave3"] for t in w1])
    m["wave1_solve_after_wave1"] = a
    m["wave1_solve_after_wave3"] = b
    m["forgetting_pp"] = a - b
    solved = [records[t["id"]]["evals"] for t in tasks if records[t["id"]]["solved"]]
    m["evals_per_solved_mean"] = float(np.mean(solved)) if solved else None
    m["evals_per_solved_median"] = float(np.median(solved)) if solved else None
    m["evals_per_task_mean"] = float(np.mean([records[t["id"]]["evals"] for t in tasks]))
    m["time_per_task_s"] = float(np.mean([records[t["id"]]["time"] for t in tasks]))
    for d in (1, 2, 3, 4):
        sv = [records[t["id"]]["evals"] for t in tasks if t["depth"] == d and records[t["id"]]["solved"]]
        m[f"evals_per_solved_depth{d}"] = float(np.mean(sv)) if sv else None
    return m

def summarize_neural(tasks, out):
    m = {}
    get = lambda t: out[(t["wave"], t["id"])]
    for d in (1, 2, 3, 4):
        ts = [t for t in tasks if t["depth"] == d]
        m[f"solve_depth{d}"] = 100 * np.mean([get(t)["id_test"]["task_solved"] for t in ts])
    m["solve_overall"] = 100 * np.mean([get(t)["id_test"]["task_solved"] for t in tasks])
    m["id_example_exact"] = 100 * np.mean([get(t)["id_test"]["example_exact"] for t in tasks])
    m["id_element"] = 100 * np.mean([get(t)["id_test"]["element"] for t in tasks])
    m["ood_task_exact"] = 100 * np.mean([get(t)["ood_test"]["task_solved"] for t in tasks])
    m["ood_example_exact"] = 100 * np.mean([get(t)["ood_test"]["example_exact"] for t in tasks])
    m["ood_element"] = 100 * np.mean([get(t)["ood_test"]["element"] for t in tasks])
    m["train_example_exact"] = 100 * np.mean([get(t)["train"]["example_exact"] for t in tasks])
    w1 = [t for t in tasks if t["wave"] == 1]
    a = 100 * np.mean([get(t)["id_test"]["task_solved"] for t in w1])
    b = 100 * np.mean([out["wave1_after_wave3"][t["id"]]["id_test"]["task_solved"] for t in w1])
    m["wave1_solve_after_wave1"] = a
    m["wave1_solve_after_wave3"] = b
    m["forgetting_pp"] = a - b
    a = 100 * np.mean([get(t)["id_test"]["example_exact"] for t in w1])
    b = 100 * np.mean([out["wave1_after_wave3"][t["id"]]["id_test"]["example_exact"] for t in w1])
    m["wave1_id_example_after_wave1"] = a
    m["wave1_id_example_after_wave3"] = b
    a = 100 * np.mean([get(t)["train"]["example_exact"] for t in w1])
    b = 100 * np.mean([out["wave1_after_wave3"][t["id"]]["train"]["example_exact"] for t in w1])
    m["wave1_train_example_after_wave1"] = a
    m["wave1_train_example_after_wave3"] = b
    m["forgetting_train_fit_pp"] = a - b
    return m

ARM_NAMES = {1: "Pure Neural Net", 2: "Pure Discrete Search", 3: "Search + Partial Credit + Library",
             4: "Unified Brain (Wake-Sleep)", 5: "Unified Brain + Daydreaming"}

def run_seed(args):
    seed, hp = args
    torch.set_num_threads(1)
    U = build_universe()
    tasks = build_tasks(seed, U)
    res = {"seed": seed, "arms": {}, "tasks": [{"id": t["id"], "depth": t["depth"], "wave": t["wave"], "canon": t["canon"],
                                                "contains_idiom": t["contains_idiom"]} for t in tasks]}
    for replay in (False, True):
        out, times = run_arm1(tasks, seed, hp, replay)
        key = "1_replay" if replay else "1"
        mm = summarize_neural(tasks, out)
        mm["time_per_task_s"] = float(np.mean(list(times.values())))
        res["arms"][key] = {"metrics": mm}
    for arm in (2, 3, 4, 5):
        records, discovered, lib = run_symbolic_arm(arm, tasks, seed, hp)
        res["arms"][str(arm)] = {"metrics": summarize_symbolic(tasks, records),
                                 "records": {str(k): v for k, v in records.items()},
                                 "discovered": discovered,
                                 "final_macros": lib.macros}
    return res

def agg(per_seed, key, metric):
    vals = [r["arms"][key]["metrics"].get(metric) for r in per_seed]
    vals = [v for v in vals if v is not None]
    if not vals:
        return None
    return {"mean": float(np.mean(vals)), "std": float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0, "values": [float(v) for v in vals]}

METRICS = ["solve_depth1", "solve_depth2", "solve_depth3", "solve_depth4", "solve_overall",
           "id_example_exact", "id_element", "ood_task_exact", "ood_example_exact", "ood_element",
           "wave1_solve_after_wave1", "wave1_solve_after_wave3", "forgetting_pp",
           "evals_per_solved_mean", "evals_per_solved_median", "evals_per_task_mean", "time_per_task_s",
           "evals_per_solved_depth1", "evals_per_solved_depth2", "evals_per_solved_depth3", "evals_per_solved_depth4",
           "train_example_exact", "wave1_train_example_after_wave1", "wave1_train_example_after_wave3", "forgetting_train_fit_pp",
           "wave1_id_example_after_wave1", "wave1_id_example_after_wave3"]

def tune(pool):
    """Hyperparameters chosen on disjoint tuning seeds 100, 101 only."""
    log = {}
    # neural
    best = None
    for lr in (1e-3, 3e-3):
        for ep in (150, 300):
            hp = {"nn_lr": lr, "nn_epochs": ep}
            rs = pool.map(tune_nn, [(s, hp) for s in TUNE_SEEDS])
            score = float(np.mean([x[0] for x in rs])); elem = float(np.mean([x[1] for x in rs]))
            log[f"nn_lr{lr}_ep{ep}"] = {"id_example_exact": score, "id_element": elem}
            key = (score, elem)
            if best is None or key > best[0]:
                best = (key, hp)
    nn_hp = best[1]
    # depth penalty for partial-credit search (arm 3)
    best = None
    for dp in (0.0, 0.05, 0.1, 0.2):
        hp = {"depth_pen": dp, "lam": 0.0, "guide_epochs": 30, "n_dreams": 600}
        rs = pool.map(tune_sym, [(s, hp, 3) for s in TUNE_SEEDS])
        score = float(np.mean(rs))
        log[f"depth_pen{dp}"] = {"arm3_solve_overall": score}
        if best is None or score > best[0]:
            best = (score, dp)
    dp = best[1]
    best = None
    for lam in (0.005, 0.01, 0.02, 0.05, 0.1):
        hp = {"depth_pen": dp, "lam": lam, "guide_epochs": 30, "n_dreams": 600}
        rs4 = pool.map(tune_sym, [(s, hp, 4) for s in TUNE_SEEDS])
        rs5 = pool.map(tune_sym, [(s, hp, 5) for s in TUNE_SEEDS])
        # one shared guide weight for Arms 4 and 5, selected on the average of both (tuning seeds only)
        score = float(np.mean(rs4 + rs5))
        log[f"lam{lam}"] = {"arm4_solve_overall": float(np.mean(rs4)), "arm5_solve_overall": float(np.mean(rs5)), "avg": score}
        if best is None or score > best[0]:
            best = (score, lam)
    hp = dict(nn_hp, depth_pen=dp, lam=best[1], guide_epochs=30, n_dreams=600)
    return hp, log

def tune_nn(args):
    seed, hp = args
    torch.set_num_threads(1)
    tasks = build_tasks(seed, build_universe())
    out, _ = run_arm1(tasks, seed, hp)
    m = summarize_neural(tasks, out)
    return m["id_example_exact"], m["id_element"]

def tune_sym(args):
    seed, hp, arm = args
    torch.set_num_threads(1)
    tasks = build_tasks(seed, build_universe())
    records, _, _ = run_symbolic_arm(arm, tasks, seed, hp)
    return summarize_symbolic(tasks, records)["solve_overall"]

def main():
    t_start = time.time()
    pool = Pool(8)
    hp, tune_log = tune(pool)
    print("tuned hp", hp, json.dumps(tune_log), flush=True)
    per_seed = pool.map(run_seed, [(s, hp) for s in EVAL_SEEDS])
    pool.close(); pool.join()
    summary = {}
    for key in ("1", "1_replay", "2", "3", "4", "5"):
        summary[key] = {mt: agg(per_seed, key, mt) for mt in METRICS}
    # discovered concepts
    disc = {}
    for key in ("3", "4", "5"):
        c = Counter()
        for r in per_seed:
            for mc in r["arms"][key]["final_macros"]:
                c[">".join(mc["expansion"])] += 1
        disc[key] = [{"macro": k, "seeds_discovered": v} for k, v in c.most_common()]
    results = {
        "experiment": "unified-brain-v1",
        "eval_seeds": EVAL_SEEDS, "tuning_seeds": TUNE_SEEDS,
        "budget_per_task": B_BUDGET, "max_program_length": MAX_SYN_DEPTH,
        "hyperparameters": hp, "tuning_log": tune_log,
        "arm_names": {**{str(k): v for k, v in ARM_NAMES.items()}, "1_replay": "Pure Neural Net (replay control)"},
        "summary": summary,
        "discovered_macros": disc,
        "per_seed": per_seed,
        "runtime_s": time.time() - t_start,
        "platform": platform.platform(), "torch": torch.__version__,
    }
    with open(os.path.join(OUT, "results.json"), "w") as f:
        json.dump(results, f, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o))
    print("done", round(time.time() - t_start, 1), "s")
    for key in summary:
        s = summary[key]
        print(key, {mt: (round(s[mt]["mean"], 1), round(s[mt]["std"], 1)) for mt in METRICS[:13] if s[mt]})

if __name__ == "__main__":
    main()
