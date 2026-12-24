# Neuro-Symbolic Ablation: Neural Intuition, Daydreaming, Partial-Credit Search and Library Compression

An unbiased 5-arm ablation testing whether combining a neural "intuition" guide and synthetic
"daydreaming" with a discrete program-library synthesizer beats each component on its own, on
few-shot compositional list-transformation tasks.

**Short version:** partial-credit scoring drove most of the gain over blind search, library
compression added a smaller extra boost on the hardest (depth-4) tasks, and the neural intuition
guide and daydreaming did not produce a measurable improvement at this scale.

## Hypothesis

Program synthesis is hard because program space is discrete and "jagged": a tiny change to a
program can turn a near-solution into a crash, so there is no smooth gradient to follow. The
hypothesis tested here is that a hybrid "unified brain" can navigate that space better than either
half alone:

- **Neural intuition** predicts which primitives to try first, shrinking the search tree.
- **Daydreaming**: during "sleep", the library composes random programs, runs them on random inputs
  and uses the resulting synthetic (input, output) problems as extra training data for the intuition.
- **Partial-credit scoring** grades *how close* a candidate program is instead of pass/fail.
- **Library compression** turns recurring multi-step fragments into reusable macros, so harder
  problems sit fewer steps away.

## The 5 matched arms

All arms receive identical tasks, identical examples and identical evaluation.

| # | Arm | Description |
|---|-----|-------------|
| 1 | Pure Neural Net | Conditional neural list transducer (GRU encoder-decoder + attention) that reads the 4 training examples as in-context task specification; trained sequentially across waves. A replay variant is reported as a control. |
| 2 | Pure Discrete Search | Uninformed breadth-first search, uniform primitive order, exact-match only. |
| 3 | Search + Partial Credit + Library | Best-first search on continuous partial credit + sleep-phase library compression (frequent 2-operation fragments become macros). |
| 4 | Unified Brain | Arm 3 + neural intuition guide trained **only** on real tasks solved in previous waves (wake-sleep). |
| 5 | Unified Brain + Daydreaming | Arm 4 + sleep-phase daydreams sampled from the current library (including an initial sleep before wave 1). |

No external LLMs and no hand-coded answers are used. The search only ever sees the 4 training
examples of a task; held-out in-distribution (ID) and out-of-distribution (OOD) examples are used
only for evaluation. Hyperparameters are selected on disjoint tuning seeds (100, 101) that share no
task set with the evaluation seeds (0-4).

### Task setup

- Domain-specific language of 16 list primitives (`add1`, `sub1`, `mul2`, `neg`, `abs`, `sq`,
  `reverse`, `sort_asc`, `sort_desc`, `drop_first`, `drop_last`, `filter_pos`, `filter_even`,
  `cumsum`, `diff`, `dedup`).
- Each task = an integer-list transformation defined by a hidden program of minimum depth 1-4.
  72 tasks per seed: 12 of depth 1 and 20 each of depths 2, 3 and 4. A share of the deeper tasks
  contains recurring 2-operation "idioms" so that library compression has something real to find.
- Per task: 4 training examples, 4 held-out ID test examples (lists of length 4-6, values in
  [-5, 5]) and 4 OOD test examples (longer lists of length 10-14, values in [-20, 20]).
- Tasks arrive in 3 waves: wave 1 = depths 1-2, wave 2 = depth 3, wave 3 = depth 4.
- Budget: arms 2-5 get **B = 2,000 candidate program evaluations per task**, identical for all.
  Maximum program length explored: 6 library symbols.
- **Solved** = the returned program (first program consistent with the 4 training examples) is
  exactly correct on all 4 held-out ID test examples. For arm 1, solved = all 4 ID test
  predictions exactly correct.

## Results

Mean ± standard deviation over the 5 held-out evaluation seeds (0-4). All numbers are read from
[`results.json`](results.json) (`summary`). Solve rates and OOD are in percent.

| Arm | Overall | Depth 1 | Depth 2 | Depth 3 | Depth 4 | OOD (example exact) | Forgetting (pp) | Evals / solved |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 1. Pure Neural Net | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.0* | n/a |
| 1r. Pure Neural Net (replay control) | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.0* | n/a |
| 2. Pure Discrete Search | 55.8 ± 4.0 | 100.0 ± 0.0 | 93.0 ± 5.7 | 46.0 ± 11.4 | 2.0 ± 2.7 | 58.7 ± 3.3 | 0.0 | 334.0 ± 81.4 |
| 3. Search + Partial Credit + Library | 80.6 ± 3.3 | 100.0 ± 0.0 | 93.0 ± 5.7 | 90.0 ± 7.1 | 47.0 ± 13.5 | 85.8 ± 5.3 | 0.0 | 153.4 ± 47.5 |
| 4. Unified Brain | 81.4 ± 3.2 | 100.0 ± 0.0 | 93.0 ± 5.7 | 90.0 ± 7.1 | 50.0 ± 12.8 | 86.0 ± 4.9 | 0.0 | 168.5 ± 54.5 |
| 5. Unified Brain + Daydreaming | 81.1 ± 2.9 | 100.0 ± 0.0 | 93.0 ± 5.7 | 90.0 ± 7.1 | 49.0 ± 10.8 | 85.8 ± 4.6 | 0.0 | 156.2 ± 40.3 |

\* Arm 1 solved 0% of wave-1 tasks both before and after wave 3, so task-level forgetting is
trivially 0. A more informative measure is retention of the memorized wave-1 **training** examples:
without replay, arm 1's fit on wave-1 training examples fell from 99.4% to 3.8%
(95.6 ± 2.1 pp lost); with replay it stayed at 99.2% (0.2 ± 1.2 pp lost). Either way, arm 1 never
generalized to held-out examples (ID example exact: 0.9% without replay, 0.8% with replay).

"Evals / solved" is the mean number of candidate program evaluations per solved task; it is not
applicable to arm 1, which does not search.

### Honest nuance: partial credit vs. compression

The jump from arm 2 (55.8%) to arm 3 (80.6%) combines two changes: partial-credit scoring and
library compression. A post-hoc diagnostic ablation (`diagnostic_ablations` in `results.json`, same
eval seeds, same budget) ran arm 3 with **compression switched off**:

| Variant | Overall | Depth 3 | Depth 4 |
|---|---:|---:|---:|
| 2. Pure Discrete Search (exact match, no compression) | 55.8 ± 4.0 | 46.0 ± 11.4 | 2.0 ± 2.7 |
| Arm 3 with partial credit only (no compression) | **79.2 ± 2.2** | 90.0 ± 7.1 | 42.0 ± 6.7 |
| 3. Partial credit + library compression | **80.6 ± 3.3** | 90.0 ± 7.1 | 47.0 ± 13.5 |

So **partial-credit scoring accounts for most of the gain** (55.8% -> 79.2%). Library compression
adds a smaller extra boost, concentrated on depth 4 (42.0% -> 47.0%, overall 79.2% -> 80.6%).
This diagnostic was run after the main experiment and was not pre-registered as an arm.

### What the data shows

- Adding the neural intuition guide (arm 4: 81.4%) or daydreaming on top of it (arm 5: 81.1%)
  changes the overall solve rate by less than 1 point versus arm 3 (80.6%), which is well within
  the across-seed standard deviation (~3 points).
- The neural guide weight was selected on the tuning seeds; the chosen value was the smallest in
  the grid (lambda = 0.005), and larger weights reduced the solve rate.
- The clearest cliff is depth 4, where blind exact-match search solves 2.0% and the
  partial-credit / library arms solve 47-50%.
- Symbolic arms show 0.0 pp forgetting of wave-1 tasks: programs stored as exact code are not
  overwritten by later learning.

![Comparison Chart](comparison_chart.png)

![Architecture Comparison](architectures.gif)

### One GIF per architecture

| Arm | Animation |
|---|---|
| 1. Pure Neural Net | ![Arm 1](gifs/arch_1_pure_neural.gif) |
| 2. Pure Discrete Search | ![Arm 2](gifs/arch_2_pure_search.gif) |
| 3. Partial Credit + Library | ![Arm 3](gifs/arch_3_partial_credit_library.gif) |
| 4. Unified Brain | ![Arm 4](gifs/arch_4_unified_brain.gif) |
| 5. Daydreaming | ![Arm 5](gifs/arch_5_daydreaming.gif) |

Results animation: ![Comparison](comparison.gif)

## Reproduce

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python experiment.py
```

`experiment.py` writes `results.json` next to itself. The original run used Python on CPU with
`torch==2.16.0+cpu` and `numpy==2.5.5` and took about 753 s on a shared 8-core machine.
Re-running regenerates the five main arms; the post-hoc diagnostic ablations stored under
`diagnostic_ablations` were produced by a separate script that is not part of this repository.
Floating-point nondeterminism across hardware or library versions can cause small differences.

## Caveats and limitations

- **Small scale.** 72 synthetic tasks per seed, 5 evaluation seeds, a 16-primitive list DSL and
  programs of depth at most 4. Nothing here should be extrapolated to general intelligence or to
  large real-world program-synthesis benchmarks.
- **Designed-in structure.** Deeper tasks were sampled so that a share of them contain recurring
  idioms, which gives library compression a real chance to help. Results on tasks without such
  structure could differ.
- **Neural baseline.** The pure neural net memorized training examples but solved 0% of held-out
  4-example tasks. It is a small from-scratch model trained on a small stream of tasks, not a
  pretrained LLM; a large pretrained model could behave very differently.
- **Neural guide not shown to help, not proven useless.** At this scale, with this guide
  architecture and training data, neural intuition and daydreaming made no measurable difference.
  Different guide designs, more tasks, or larger libraries are untested.
- **Post-hoc diagnostic.** The partial-credit-only control (79.2%) was run after the main
  experiment.
- **Timing.** Wall-clock times in `results.json` were measured on a shared machine with parallel
  workers; evaluation counts are the hardware-independent efficiency measure.

## Files

- `experiment.py` - full experiment (task generation, all arms, evaluation, writes `results.json`)
- `results.json` - raw results: configuration, hyperparameters, tuning log, per-arm summary,
  per-seed records, discovered macros, and post-hoc diagnostic ablations
- `comparison_chart.png`, `comparison.gif` - results visuals
- `architectures.gif`, `gifs/` - animations of how each architecture works

## License

MIT License. Copyright (c) 2026 Amit Bar Gil. See [LICENSE](LICENSE).
