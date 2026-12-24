# Neuro-Symbolic Ablation v1.0 (preserved snapshot)

This directory is the unmodified v1.0 experiment. Files were moved here from the repository root so the original code, results, and figures remain permanently available.

## Contents

- `experiment.py` — full v1.0 experiment (task generation, all arms, evaluation)
- `results.json` — raw v1.0 results
- `comparison_chart.png`, `comparison.gif` — results visuals
- `architectures.gif`, `gifs/` — architecture animations
- `requirements.txt` — v1.0 dependency pins

## What v1.0 actually executed

The v1.0 README described Arm 1 as a support-conditioned neural transducer that reads four training examples. The executed entry point was `run_arm1()`, which constructed `TaskNet`. `TaskNet` receives a task-id embedding and the query input. It does not read the four support pairs.

A `Transducer` class that *does* consume support pairs is defined in `experiment.py`, but `main()`, `run_seed()`, and `run_arm1()` never call it.

`search_best_first()` is defined twice. Python keeps the second definition (child-scored partial credit with a depth penalty). The first definition is dead code.

The 0% Arm 1 result is a task-id memorization diagnostic. It is not evidence against few-shot neural learning.

See [`../docs/AUDIT-v1.md`](../docs/AUDIT-v1.md) for the full methodology audit.

## Reproduce the original run

```bash
cd v1
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python experiment.py
```

`experiment.py` writes `results.json` next to itself.
