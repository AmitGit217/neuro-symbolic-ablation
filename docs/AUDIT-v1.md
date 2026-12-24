# Audit of Neuro-Symbolic Ablation v1.0

**Repository:** `AmitGit217/neuro-symbolic-ablation`  
**Snapshot:** `v1/` (moved from the repository root without edits)  
**Commit audited:** `60d1752` (`Add unified neuro-symbolic brain 5-arm ablation experiment`)  
**Auditor scope:** Phase 0 of the Neuro-Symbolic Ablation v2.0 specification

This audit records what `v1/experiment.py` actually executed, where examples flowed, and which claims in the original README diverged from the code.

---

## 1. Entry points actually executed

`v1/experiment.py` `main()` (lines 1050–1085) does the following:

1. Tunes hyperparameters on seeds `{100, 101}` via `tune()`.
2. Runs `run_seed()` on evaluation seeds `{0, 1, 2, 3, 4}`.
3. Writes `results.json`.

`run_seed()` (lines 961–980) executes:

| Reported arm | Function actually called | Model / search actually used |
|---|---|---|
| 1 Pure Neural Net | `run_arm1(..., replay=False)` | `TaskNet` |
| 1r replay control | `run_arm1(..., replay=True)` | `TaskNet` |
| 2 Pure Discrete Search | `run_symbolic_arm(2, ...)` | `search_bfs` |
| 3 Partial credit + library | `run_symbolic_arm(3, ...)` | second `search_best_first` |
| 4 Unified Brain | `run_symbolic_arm(4, ...)` | second `search_best_first` + `Guide` |
| 5 Daydreaming | `run_symbolic_arm(5, ...)` | second `search_best_first` + `Guide` + `daydream` |

### 1.1 Arm 1 used `TaskNet`, not `Transducer` (critical)

The original README stated:

> Conditional neural list transducer (GRU encoder-decoder + attention) that reads the 4 training examples as in-context task specification.

The executed path is `run_arm1()` (lines 784–806):

```python
tid = {t["id"]: i for i, t in enumerate(tasks)}
m = TaskNet(len(tasks))
...
data = [(tid[t["id"]], x, y) for t in wt for x, y in t["train"]]
train_tasknet(m, data, hp["nn_epochs"], hp["nn_lr"], seed * 10 + wave)
...
out[(wave, t["id"])] = eval_tasknet(m, t, tid[t["id"]])
```

`TaskNet` (lines 699–754):

- Owns `self.temb = nn.Embedding(n_tasks, dt)`.
- `fwd()` takes `tids` and query lists. Support input/output pairs are not arguments.
- `greedy(s, tid, queries)` looks up the task embedding and decodes from the query alone.
- Training examples are the **same evaluation tasks'** four train pairs, keyed by task id.

`eval_tasknet` scores `train`, `id_test`, and `ood_test` by calling `m.greedy(tid, queries)`. The four support pairs never enter the forward pass.

A genuine support-conditioned model **is defined** and **never executed**:

| Symbol | Lines | Called from `main` / `run_seed` / `run_arm1`? |
|---|---|---|
| `Transducer` | 517–602 | No |
| `neural_instances` | 604–616 | No |
| `train_transducer` | 618–641 | No |
| `eval_transducer` | 643–653 | No |

`tune_nn()` also calls `run_arm1()`, so neural hyperparameter selection (`nn_lr`, `nn_epochs`) was performed on `TaskNet`, scored by **ID test** example-exact accuracy on the tuning seeds.

**Consequence:** the stored 0.0% Arm 1 solve rate measures a task-id conditioned memorizer that never saw support pairs at inference. It is not a measurement of few-shot neural transduction.

`results.json` `tuning_log` confirms the executed neural tuner: ID example-exact on tuning seeds stayed near 1.2–1.7%, matching a model that can fit some training tokens via task embeddings while failing held-out queries.

### 1.2 Duplicate `search_best_first()` 

Two functions share the name `search_best_first`:

| Definition | Lines | Scoring | Used at runtime? |
|---|---|---|---|
| First | 293–326 | Parent partial credit + optional guide log-prob; children expanded when popped | No. Rebound by the second `def`. |
| Second | 656–696 | Child partial credit − `depth_pen * len(child)` + optional guide term; children evaluated when generated | Yes. `run_symbolic_arm` and the tuned `depth_pen` refer to this body. |

Python binds the second definition. The first is unreachable after import. Hyperparameter `depth_pen` (selected value `0.2` in `results.json`) only exists on the second definition.

v2.0 keeps a single `search_best_first` in `search/best_first.py`. `v1/experiment.py` is left unchanged.

### 1.3 Other executed search / library / guide paths

- Arm 2: `search_bfs` (lines 267–291). Uniform primitive index order `0 .. n-1`. Exact match on the four train outputs. No deduplication. Returns the first train-consistent program.
- Arms 3–5: second `search_best_first`. Priority uses **train** targets only (`tg = [y for _, y in task["train"]]`).
- After a train-fitting program is returned, `eval_program` scores `id_test` and `ood_test`. Those scores are recorded; they are not fed back into search.
- Sleep compression (`compress_library`, lines 329–355) runs for `arm >= 3` after waves 1 and 2.
- Arms 4–5 train `Guide` on `task_features(t["train"])` of programs that fit the four train examples.

---

## 2. Data paths for support, validation, and test examples

v1.0 generated three example lists per task (`build_tasks`, lines 217–229):

| Field | Role in v1.0 | Count | Distribution |
|---|---|---|---|
| `train` | Search objective, neural training, guide features, compression eligibility | 4 | length 4–6, values in `[-5, 5]` |
| `id_test` | Evaluation and neural tuning score | 4 | same as train, disjoint inputs |
| `ood_test` | Evaluation | 4 | length 10–14, values in `[-20, 20]` |

There was **no independent validation split**. A program that fitted the four train examples was treated as solved for library and guide updates, even when it failed `id_test`.

### 2.1 Path diagram

```text
build_universe()  -- probes (seed 0) --> behavioral signatures
        |
build_tasks(seed)
        |
        +-- train[4] --------+------------------+------------------+------------------+
        |                    |                  |                  |                  |
        |                    v                  v                  v                  v
        |              search_bfs /      TaskNet.train        Guide features     neural tune
        |              search_best_first  (task id + query)    (arms 4-5)        (tune_nn uses
        |                    |                  |                  |             ID test, not train)
        |                    v                  |                  |
        |           train-consistent            |                  |
        |           program (unverified)        |                  |
        |                    |                  |                  |
        |                    +---> compress_library (arms 3-5)     |
        |                    |         ^                           |
        |                    |         |  NO validation gate       |
        |                    +---------+---------------------------+
        |                    |
        |                    +---> real_samples for Guide (arms 4-5)
        |                              ^
        |                              |  NO validation gate
        |
        +-- id_test[4] -----> eval_program / eval_tasknet / tune_nn / tune_sym
        |                     (recorded; not used as search targets)
        |
        +-- ood_test[4] ----> eval_program / eval_tasknet
                              (recorded; not used as search targets)
```

### 2.2 Where unverified support-only programs entered trusted stores

`run_symbolic_arm` (lines 854–863):

```python
if prog is not None:
    solved_this_wave.append((t, prog, feats))
...
if arm >= 3 and wave < 3:
    added = compress_library(lib, [p for _, p, _ in solved_this_wave], wave)
```

`prog is not None` means only: the search found a program whose outputs equal the four **train** targets. `id_test` is computed into `rec["solved"]` and then ignored by compression.

The same unverified programs enter neural guidance:

```python
if guided and wave < 3:
    for t, prog, feats in solved_this_wave:
        real_samples.append((lib, f, prog))
```

`daydream()` (arm 5) samples programs from the current library, including macros mined from those unverified programs, and trains the guide on the resulting synthetic pairs.

**Flag:** unverified support-only programs entered both macro compression and neural guidance training.

### 2.3 Search vs evaluation leakage

For symbolic arms, search and partial-credit scoring read `task["train"]` only. ID and OOD examples are used after the program is chosen. That part of the original README matches the code.

Caveats that still matter:

1. **Neural tuning used ID test scores** (`tune_nn` returns `id_example_exact` on seeds 100 and 101). Tuning seeds are disjoint from evaluation seeds, so this is not evaluation-set leakage. It is still selection on held-out examples of the tuning tasks.
2. **Symbolic tuning used `solve_overall`**, which is ID-test task success on the tuning seeds (`tune_sym`).
3. **`TaskNet` trained on the evaluation tasks' own train pairs**, with task ids as features. That is memorization of the evaluation stream, not few-shot transfer.
4. **Daydream inputs** are freshly sampled lists, not copied test examples. They do reuse the ID length/value range (75%) and the OOD length/value range (25%). That is distribution overlap, not example identity leakage.
5. **Probe lists** used to build the program universe (`make_probes`, seed 0) are independent of task examples.

### 2.4 What v1.0 did not have

- Independent validation examples for candidate programs
- Search-state deduplication
- Separate accounting of primitive operations vs candidate evaluations
- A support-conditioned neural arm in the executed path
- More than one DSL
- More than five evaluation seeds
- Program depth above 4 at generation time (search depth limit was 6 library symbols)

---

## 3. Updated execution diagram (accurate to v1.0)

```text
                         main()
                           |
              tune() on seeds 100, 101
                 |                    |
           tune_nn -> run_arm1     tune_sym -> run_symbolic_arm
           (TaskNet; score =       (score = ID-test solve rate)
            ID-test example exact)
                           |
              run_seed(eval seeds 0..4)
                           |
         +-----------------+------------------+
         |                                    |
    run_arm1                             run_symbolic_arm
    TaskNet(n_tasks)                     Library()
    task-id embedding                    |
    train on eval-task                   +-- arm 2: search_bfs (exact train match)
    TRAIN pairs                          +-- arms 3-5: 2nd search_best_first
    greedy(tid, query)                   |     partial credit on TRAIN only
    NO support pairs                     +-- if train fit: record program
         |                               +-- eval ID/OOD after the fact
         v                               +-- sleep: compress_library on
    ID/OOD predictions                        train-fit programs (unverified)
                                         +-- arms 4-5: train Guide on those
                                              same unverified programs
                                         +-- arm 5: daydream from library
                           |
                    results.json
```

Unused definitions that the original README described as if they ran:

- `Transducer`, `train_transducer`, `eval_transducer`, `neural_instances`
- first `search_best_first` (parent-scored)

---

## 4. README vs code divergences (corrected in the root README)

| Original README claim | What the code did |
|---|---|
| Arm 1 reads the 4 training examples as in-context task specification | `run_arm1` ran `TaskNet` with task-id embeddings; support pairs were unused at inference |
| Arm 1 is a pure neural few-shot baseline | Arm 1 trained on the evaluation tasks themselves, keyed by task id |
| 0% neural result is evidence about the described transducer | 0% is the `TaskNet` memorization diagnostic |
| "The search only ever sees the 4 training examples" | True for symbolic search scoring. Neural Arm 1 never used those examples as a task specification |
| Hyperparameters selected on tuning seeds | True, and selection used ID-test metrics of those tuning tasks |
| Library compression uses solved tasks | "Solved" for compression meant train-fit, not held-out generalization |

The original numerical table in `v1/results.json` is left intact. The root README now labels Arm 1 as a task-id diagnostic and points readers at `v1/` for the historical record.

---

## 5. Search and measurement issues carried into v2.0 requirements

1. Duplicate `search_best_first` — removed in v2.0; preserved in `v1/experiment.py`.
2. No systematic deduplication of equivalent states (same expansion via macros, or same behavior on independent probes).
3. Budget counted candidate evaluations only. Primitive applications inside macros were invisible to the budget.
4. Search success (train fit) and generalization (ID/OOD exact match) were mixed in the headline "solved" metric. v2.0 records both, plus independent validation exact match.
5. Compression counted every adjacent pair occurrence, including repeats inside one program, and did not require cross-task support.

---

## 6. Benchmark limitations (unchanged historical facts)

- One list DSL, 16 primitives.
- Five evaluation seeds.
- Hidden programs of depth at most 4.
- Depth-2/3/4 sampling deliberately enriched recurring idioms (`IDIOMS`, ~60% of depth 3–4 tasks).
- OOD differed mainly by longer lists and larger values.

These limits are documented so later v2.0 phases can widen the benchmark without rewriting history.

---

## 7. Phase 0 preservation actions

- Moved `experiment.py`, `results.json`, `comparison_chart.png`, `comparison.gif`, `architectures.gif`, `gifs/`, and `requirements.txt` into `v1/` with git history preserved as renames.
- Added `v1/README.md` describing the snapshot and the Arm 1 / duplicate-search facts.
- Corrected the root `README.md` so v1.0 claims match `v1/experiment.py`.
- Left `v1/experiment.py` byte-identical to the original root file.
