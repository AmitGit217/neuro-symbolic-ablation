"""Phase 4 figures. Reads frozen evaluation outputs and writes reports/figures/."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
ARMS = ("A0", "A1", "A2", "A3", "A4", "A5", "A6", "A7", "A8")
CONDITIONS = (
    "standard_iid",
    "unseen_compositions",
    "no_idioms",
    "high_idiom_reuse",
    "longer_inputs",
    "larger_values",
    "cross_dsl",
)
DSLS = ("lists", "arithmetic", "strings", "grids", "fsm")


def _load(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _ensure(fig_dir: Path) -> Path:
    fig_dir.mkdir(parents=True, exist_ok=True)
    return fig_dir


def plot_accuracy_by_arm(stats: dict[str, Any], fig_dir: Path) -> Path:
    fig, ax = plt.subplots(figsize=(10, 5))
    xs = np.arange(len(ARMS))
    id_means, id_err, ood_means, ood_err = [], [], [], []
    for arm in ARMS:
        summary = stats["arm_summaries"].get(arm, {})
        id_s = summary.get("id_exact", {})
        ood_s = summary.get("ood_exact", {})
        id_means.append(100 * float(id_s.get("mean") or 0.0))
        ood_means.append(100 * float(ood_s.get("mean") or 0.0))
        id_err.append(
            [
                100 * (float(id_s.get("mean") or 0.0) - float(id_s.get("ci95_low") or 0.0)),
                100 * (float(id_s.get("ci95_high") or 0.0) - float(id_s.get("mean") or 0.0)),
            ]
        )
        ood_err.append(
            [
                100 * (float(ood_s.get("mean") or 0.0) - float(ood_s.get("ci95_low") or 0.0)),
                100 * (float(ood_s.get("ci95_high") or 0.0) - float(ood_s.get("mean") or 0.0)),
            ]
        )
    id_err_arr = np.array(id_err).T
    ood_err_arr = np.array(ood_err).T
    ax.errorbar(xs - 0.12, id_means, yerr=id_err_arr, fmt="o", capsize=3, label="ID exact")
    ax.errorbar(xs + 0.12, ood_means, yerr=ood_err_arr, fmt="s", capsize=3, label="OOD exact")
    ax.set_xticks(xs)
    ax.set_xticklabels(ARMS)
    ax.set_ylabel("Exact accuracy (%)")
    ax.set_xlabel("Experimental arm")
    ax.set_title("ID and OOD exact accuracy by arm (seed-grouped 95% CI)")
    ax.set_ylim(0, 100)
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    path = fig_dir / "01_accuracy_by_arm.png"
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)
    return path


def plot_accuracy_by_depth(stats: dict[str, Any], fig_dir: Path) -> Path:
    fig, ax = plt.subplots(figsize=(10, 5))
    depths = [str(d) for d in range(1, 9)]
    for arm in ("A0", "A1", "A3", "A5", "A6", "A7"):
        ys = []
        block = stats.get("breakdowns", {}).get(arm, {}).get("depth", {})
        for depth in depths:
            ys.append(100 * float((block.get(depth) or {}).get("mean") or 0.0))
        ax.plot(depths, ys, marker="o", label=arm)
    ax.set_xlabel("Program depth")
    ax.set_ylabel("ID exact accuracy (%)")
    ax.set_title("Accuracy by program depth")
    ax.set_ylim(0, 100)
    ax.legend(ncol=3)
    ax.grid(alpha=0.3)
    path = fig_dir / "02_accuracy_by_depth.png"
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)
    return path


def plot_accuracy_by_dsl(stats: dict[str, Any], fig_dir: Path) -> Path:
    fig, ax = plt.subplots(figsize=(10, 5))
    xs = np.arange(len(DSLS))
    width = 0.12
    arms = ("A0", "A1", "A3", "A5", "A6", "A7")
    for i, arm in enumerate(arms):
        ys = []
        block = stats.get("breakdowns", {}).get(arm, {}).get("dsl", {})
        for dsl in DSLS:
            ys.append(100 * float((block.get(dsl) or {}).get("mean") or 0.0))
        ax.bar(xs + (i - 2.5) * width, ys, width=width, label=arm)
    ax.set_xticks(xs)
    ax.set_xticklabels(DSLS)
    ax.set_ylabel("ID exact accuracy (%)")
    ax.set_title("Accuracy by DSL family")
    ax.set_ylim(0, 100)
    ax.legend(ncol=3)
    ax.grid(axis="y", alpha=0.3)
    path = fig_dir / "03_accuracy_by_dsl.png"
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)
    return path


def plot_accuracy_by_condition(stats: dict[str, Any], fig_dir: Path) -> Path:
    fig, ax = plt.subplots(figsize=(11, 5.5))
    xs = np.arange(len(CONDITIONS))
    arms = ("A1", "A3", "A6", "A7")
    width = 0.18
    cond = stats.get("condition_breakdown", {})
    for i, arm in enumerate(arms):
        ys = []
        for name in CONDITIONS:
            block = ((cond.get(name) or {}).get(arm) or {}).get("id_exact") or {}
            ys.append(100 * float(block.get("mean") or 0.0))
        ax.bar(xs + (i - 1.5) * width, ys, width=width, label=arm)
    ax.set_xticks(xs)
    ax.set_xticklabels(CONDITIONS, rotation=20, ha="right")
    ax.set_ylabel("ID exact accuracy (%)")
    ax.set_title("Accuracy by structural generalization condition")
    ax.set_ylim(0, 100)
    # Highlight the idiom contrast.
    for idx, name in enumerate(CONDITIONS):
        if name in {"no_idioms", "high_idiom_reuse"}:
            ax.axvspan(idx - 0.45, idx + 0.45, color="gold", alpha=0.12)
    ax.legend(ncol=4)
    ax.grid(axis="y", alpha=0.3)
    path = fig_dir / "04_accuracy_by_condition.png"
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)
    return path


def plot_accuracy_vs_compute(stats: dict[str, Any], fig_dir: Path) -> Path:
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.8))
    curves = stats.get("budget_curves", {})
    trunc = curves.get("truncation", {})
    reruns = curves.get("reruns", {})
    for arm, rows in list(trunc.items()) + list(reruns.items()):
        xs = [row["budget"] for row in rows]
        ys = [100 * float(row.get("id_exact") or 0.0) for row in rows]
        axes[0].plot(xs, ys, marker="o", label=arm)
    axes[0].set_xlabel("Candidate-evaluation budget")
    axes[0].set_ylabel("ID exact accuracy (%)")
    axes[0].set_title("Accuracy vs candidate budget")
    axes[0].legend(ncol=2, fontsize=8)
    axes[0].grid(alpha=0.3)

    resources = stats.get("resources", {})
    summaries = stats.get("arm_summaries", {})
    for arm in ARMS:
        wall = float((resources.get(arm) or {}).get("wall_ms") or 0.0) / 1000.0
        acc = 100 * float(((summaries.get(arm) or {}).get("id_exact") or {}).get("mean") or 0.0)
        axes[1].scatter(wall, acc, s=40)
        axes[1].annotate(arm, (wall, acc), textcoords="offset points", xytext=(4, 4), fontsize=8)
    axes[1].set_xlabel("Wall-clock seconds (sum over slices)")
    axes[1].set_ylabel("ID exact accuracy (%)")
    axes[1].set_title("Accuracy vs wall-clock compute")
    axes[1].grid(alpha=0.3)
    path = fig_dir / "05_accuracy_vs_compute.png"
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)
    return path


def plot_macro_library_growth(stats: dict[str, Any], fig_dir: Path) -> Path:
    fig, ax = plt.subplots(figsize=(8, 4.8))
    library = stats.get("library", {})
    for arm in ("A2", "A3", "A5", "A6", "A7"):
        traces = (library.get(arm) or {}).get("library_trace") or []
        by_wave: dict[int, list[int]] = {}
        used: dict[int, list[int]] = {}
        for row in traces:
            wave = int(row.get("wave") or 0)
            by_wave.setdefault(wave, []).append(int(row.get("n_macros") or 0))
            used.setdefault(wave, []).append(int(row.get("macros_used") or 0))
        waves = sorted(by_wave)
        if not waves:
            continue
        means = [float(np.mean(by_wave[w])) for w in waves]
        ax.plot(waves, means, marker="o", label=f"{arm} macros")
    ax.set_xlabel("Wave")
    ax.set_ylabel("Mean verified macros in library")
    ax.set_title("Macro library growth over waves")
    ax.legend()
    ax.grid(alpha=0.3)
    path = fig_dir / "06_macro_library_growth.png"
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)
    return path


def plot_daydreaming_before_after(stats: dict[str, Any], fig_dir: Path) -> Path:
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.8))
    library = stats.get("library", {})
    controls = {
        "none / A5": library.get("A5") or {},
        "random": library.get("A6_random") or {},
        "library / A6": library.get("A6") or {},
        "difficulty": library.get("A6_difficulty_controlled") or {},
    }
    labels = list(controls)
    before, after = [], []
    for name, extra in controls.items():
        traces = extra.get("guide_trace") or []
        pre = [row.get("next_symbol_accuracy") for row in traces if str(row.get("stage", "")).startswith("after_wave")]
        post = [row.get("next_symbol_accuracy") for row in traces if str(row.get("stage", "")).startswith("daydream")]
        before.append(100 * float(np.mean([p for p in pre if p is not None])) if any(p is not None for p in pre) else 0.0)
        after.append(100 * float(np.mean([p for p in post if p is not None])) if any(p is not None for p in post) else before[-1])
    xs = np.arange(len(labels))
    axes[0].bar(xs - 0.18, before, width=0.36, label="After real-task update")
    axes[0].bar(xs + 0.18, after, width=0.36, label="After daydream update")
    axes[0].set_xticks(xs)
    axes[0].set_xticklabels(labels, rotation=15, ha="right")
    axes[0].set_ylabel("Guide next-symbol accuracy (%)")
    axes[0].set_title("Neural guide before and after daydreaming")
    axes[0].legend(fontsize=8)
    axes[0].grid(axis="y", alpha=0.3)

    summaries = stats.get("ablation_summaries", {})
    arm_sum = stats.get("arm_summaries", {})
    real = {
        "none / A5": ((arm_sum.get("A5") or {}).get("id_exact") or {}).get("mean"),
        "random": ((summaries.get("A6_random") or {}).get("id_exact") or {}).get("mean"),
        "library / A6": ((arm_sum.get("A6") or {}).get("id_exact") or {}).get("mean"),
        "difficulty": ((summaries.get("A6_difficulty_controlled") or {}).get("id_exact") or {}).get("mean"),
    }
    axes[1].bar(labels, [100 * float(real[k] or 0.0) for k in labels])
    axes[1].set_ylabel("Real-task ID exact accuracy (%)")
    axes[1].set_title("Daydreaming controls on real tasks")
    axes[1].tick_params(axis="x", rotation=15)
    axes[1].grid(axis="y", alpha=0.3)
    path = fig_dir / "07_daydreaming_before_after.png"
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)
    return path


def plot_paired_differences(stats: dict[str, Any], fig_dir: Path) -> Path:
    rows = list(stats.get("primary_comparisons_id") or [])
    fig, ax = plt.subplots(figsize=(8.5, 5))
    ys = np.arange(len(rows))[::-1]
    for y, row in zip(ys, rows):
        mean = 100 * float(row["mean_difference"])
        lo = 100 * float(row["ci95_low"])
        hi = 100 * float(row["ci95_high"])
        ax.plot([lo, hi], [y, y], color="black")
        ax.plot(mean, y, "o", color="tab:blue")
        ax.text(hi + 0.3, y, f"{row['treatment']} vs {row['control']}", va="center", fontsize=8)
    ax.axvline(0.0, color="gray", linestyle="--")
    ax.set_yticks(ys)
    ax.set_yticklabels([f"{row['treatment']} vs {row['control']}" for row in rows])
    ax.set_xlabel("Paired ID exact difference (percentage points)")
    ax.set_title("Primary comparisons with 95% paired bootstrap CIs")
    ax.grid(axis="x", alpha=0.3)
    path = fig_dir / "08_paired_differences_ci.png"
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)
    return path


def render_all(
    stats_path: str | Path | None = None,
    fig_dir: str | Path | None = None,
) -> list[Path]:
    stats = _load(Path(stats_path or (ROOT / "outputs" / "phase4_full" / "statistics.json")))
    out = _ensure(Path(fig_dir or (ROOT / "reports" / "figures")))
    return [
        plot_accuracy_by_arm(stats, out),
        plot_accuracy_by_depth(stats, out),
        plot_accuracy_by_dsl(stats, out),
        plot_accuracy_by_condition(stats, out),
        plot_accuracy_vs_compute(stats, out),
        plot_macro_library_growth(stats, out),
        plot_daydreaming_before_after(stats, out),
        plot_paired_differences(stats, out),
    ]


if __name__ == "__main__":
    for path in render_all():
        print(path)
