"""Write the Phase 2 pilot markdown report. Results are never labeled as Phase 4."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Sequence

from evaluation.statistics import PairedComparison

PILOT_BANNER = "PILOT — NOT FINAL BENCHMARK"


def _pct(value: float | None) -> str:
    if value is None:
        return "n/a"
    return f"{100.0 * float(value):.1f}%"


def _fmt(value: float | None, digits: int = 3) -> str:
    if value is None:
        return "n/a"
    return f"{float(value):.{digits}f}"


def render_phase2_report(payload: dict[str, Any]) -> str:
    lines = [
        f"# Phase 2 controlled ablation ({PILOT_BANNER})",
        "",
        f"**Status:** {PILOT_BANNER}. These numbers are a small end-to-end pilot on the original list DSL. They are not the Phase 4 10,000-task benchmark.",
        "",
        "## Protocol",
        "",
        f"- Label: `{payload.get('label', PILOT_BANNER)}`",
        f"- Evaluation seeds: {payload.get('evaluation_seeds')}",
        f"- Tasks per seed: {payload.get('tasks_per_seed')}",
        f"- Candidate-evaluation budget: {payload.get('candidate_evaluations')}",
        f"- Development seeds used for tuning: {payload.get('development_seeds')}",
        f"- Frozen guidance weights: `{payload.get('guidance_weights')}`",
        "",
        "## Arm metrics",
        "",
        "| Arm | Role | ID exact | OOD exact | Support exact | Mean candidate evals |",
        "|---|---|---:|---:|---:|---:|",
    ]
    roles = {
        "A0": "symbolic baseline",
        "A1": "partial credit",
        "A2": "verified macros",
        "A3": "macros + dedup",
        "A4": "neural baseline",
        "A5": "A3 + guidance",
        "A6": "A5 + daydreaming",
        "A7": "learned abstractions",
        "A8": "memorization diagnostic",
    }
    for arm, metrics in payload.get("arm_metrics", {}).items():
        lines.append(
            "| {arm} | {role} | {id_} | {ood} | {sup} | {evals} |".format(
                arm=arm,
                role=roles.get(arm, "ablation"),
                id_=_pct(metrics.get("id_exact_rate")),
                ood=_pct(metrics.get("ood_exact_rate")),
                sup=_pct(metrics.get("support_exact_rate")),
                evals=_fmt(metrics.get("candidate_evaluations_mean"), 1),
            )
        )

    lines += [
        "",
        "## Primary paired comparisons (ID exact, seed-grouped)",
        "",
        "| Comparison | Mean diff | SD | 95% CI | Cohen's dz | p | Holm p |",
        "|---|---:|---:|---|---:|---:|---:|",
    ]
    for row in payload.get("primary_comparisons", []):
        lines.append(
            "| {t} vs {c} | {md} | {sd} | [{lo}, {hi}] | {dz} | {p} | {ph} |".format(
                t=row["treatment"],
                c=row["control"],
                md=_fmt(row["mean_difference"]),
                sd=_fmt(row["std_difference"]),
                lo=_fmt(row["ci95_low"]),
                hi=_fmt(row["ci95_high"]),
                dz=_fmt(row["cohens_dz"]),
                p=_fmt(row["p_value"], 4),
                ph=_fmt(row["p_holm"], 4),
            )
        )

    lines += [
        "",
        "## Dual budget accounting",
        "",
        "| Arm | Candidate evals | Wall ms | CPU ms | Peak RSS bytes | Primitive ops | Neural evals |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for arm, res in payload.get("resources", {}).items():
        lines.append(
            "| {arm} | {ce} | {wall} | {cpu} | {rss} | {ops} | {ne} |".format(
                arm=arm,
                ce=res.get("candidate_evaluations"),
                wall=_fmt(res.get("wall_ms"), 1),
                cpu=_fmt(res.get("cpu_ms"), 1),
                rss=res.get("peak_rss_bytes"),
                ops=res.get("primitive_ops"),
                ne=res.get("neural_evals"),
            )
        )

    lines += ["", "## Validation and deduplication ablations", ""]
    for name, metrics in payload.get("ablation_metrics", {}).items():
        lines.append(
            f"- `{name}`: ID exact {_pct(metrics.get('id_exact_rate'))}, "
            f"OOD exact {_pct(metrics.get('ood_exact_rate'))}"
        )

    lines += ["", "## A6 daydreaming controls", ""]
    for name, metrics in payload.get("daydream_controls", {}).items():
        lines.append(
            f"- `{name}`: ID exact {_pct(metrics.get('id_exact_rate'))}, "
            f"OOD exact {_pct(metrics.get('ood_exact_rate'))}"
        )

    lines += [
        "",
        "## Notes",
        "",
        "- A4 is the support-conditioned neural baseline.",
        "- A8 is a task-id memorization diagnostic and is not a few-shot baseline.",
        "- A7 discovers variable-length abstractions and does not reuse A2 pair macros.",
        "- Guidance weights were tuned on development seeds only and then frozen.",
        f"- {PILOT_BANNER}.",
        "",
    ]
    return "\n".join(lines)


def write_phase2_report(output_dir: str | Path, payload: dict[str, Any]) -> Path:
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    markdown = render_phase2_report(payload)
    path = out / "PILOT_NOT_FINAL_BENCHMARK.md"
    path.write_text(markdown, encoding="utf-8")
    (out / "summary.json").write_text(
        json.dumps(payload, indent=2, sort_keys=True, default=str), encoding="utf-8"
    )
    return path


def comparisons_to_dicts(rows: Sequence[PairedComparison]) -> list[dict[str, Any]]:
    return [row.to_dict() for row in rows]
