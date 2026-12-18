"""Figures for the ablation report.

Design rules (identical to the sibling project, so both read as one system):
categorical hues assigned in a fixed order and never cycled, one y-axis per
panel, recessive grid and axes, neutral text ink, a legend whenever two or more
series share a panel.  Where more than three series would have to be told apart
by colour alone, the figure becomes small multiples instead.
"""
from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

SERIES = ("#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647")
TEXT_PRIMARY = "#191919"
TEXT_SECONDARY = "#666666"
GRID = "#e5e5e5"
SURFACE = "#ffffff"

_STYLE = {
    "figure.facecolor": SURFACE,
    "axes.facecolor": SURFACE,
    "axes.edgecolor": GRID,
    "axes.labelcolor": TEXT_SECONDARY,
    "axes.titlecolor": TEXT_PRIMARY,
    "axes.titlesize": 12,
    "axes.titleweight": "bold",
    "axes.labelsize": 10,
    "axes.grid": True,
    "axes.axisbelow": True,
    "grid.color": GRID,
    "grid.linewidth": 0.8,
    "xtick.color": TEXT_SECONDARY,
    "ytick.color": TEXT_SECONDARY,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "legend.frameon": False,
    "legend.fontsize": 9,
    "lines.linewidth": 2.0,
    "font.size": 10,
    "savefig.dpi": 160,
    "savefig.bbox": "tight",
}


def apply_style() -> None:
    plt.rcParams.update(_STYLE)


def _despine(ax) -> None:
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)


def _save(fig, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)
    return path


def success_by_arm(
    summary: Sequence[dict[str, Any]],
    records: Sequence[dict[str, Any]],
    path: Path,
    expert: float | None = None,
) -> Path:
    """Closed-loop success per arm, with every individual seed overlaid."""
    apply_style()
    arms = [r["arm"] for r in summary]
    means = np.array([r["success_rate_mean"] * 100 for r in summary])
    x = np.arange(len(arms))

    fig, ax = plt.subplots(figsize=(9.5, 4.6))
    ax.bar(x, means, 0.6, color=SERIES[0], edgecolor=SURFACE, linewidth=2,
           label="mean over seeds")
    for i, arm in enumerate(arms):
        seeds = [r["best"]["rollout"]["success_rate"] * 100 for r in records if r["arm"] == arm]
        ax.scatter(
            np.full(len(seeds), i), seeds, s=34, color=TEXT_PRIMARY, zorder=3,
            edgecolor=SURFACE, linewidth=1.2,
            label="individual seed" if i == 0 else None,
        )
    if expert is not None:
        ax.axhline(expert * 100, color=SERIES[1], linestyle="--", linewidth=1.6,
                   label="scripted expert")
    for i, m in enumerate(means):
        ax.annotate(f"{m:.0f}%", (i, m), textcoords="offset points", xytext=(0, 6),
                    ha="center", fontsize=9, color=TEXT_SECONDARY)
    ax.set_xticks(x, arms, rotation=18, ha="right")
    ax.set_ylabel("closed-loop success rate [%]")
    ax.set_ylim(0, max(105, means.max() * 1.25))
    ax.set_title("Task success after fine-tuning, by adaptation method")
    ax.grid(axis="x", visible=False)
    ax.legend(loc="upper right", ncols=3)
    _despine(ax)
    return _save(fig, path)


def success_vs_checkpoint(records: Sequence[dict[str, Any]], path: Path) -> Path:
    """Small multiples: success across checkpoints, one panel per arm."""
    apply_style()
    arms = list(dict.fromkeys(r["arm"] for r in records))
    ncols = min(4, len(arms))
    nrows = int(np.ceil(len(arms) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(3.1 * ncols, 2.6 * nrows),
                             sharey=True, sharex=True)
    axes = np.atleast_1d(axes).ravel()
    for i, arm in enumerate(arms):
        ax = axes[i]
        for rec in (r for r in records if r["arm"] == arm):
            evals = rec.get("checkpoints") or []
            steps = [e["step"] for e in evals]
            vals = [e["rollout"]["success_rate"] * 100 for e in evals]
            ax.plot(steps, vals, color=SERIES[0], alpha=0.85, marker="o", markersize=4)
        ax.set_title(arm, fontsize=10, loc="left")
        ax.set_ylim(-4, 104)
        _despine(ax)
    for extra in axes[len(arms):]:
        extra.set_visible(False)
    fig.supxlabel("training step", color=TEXT_SECONDARY, fontsize=10)
    fig.supylabel("success rate [%]", color=TEXT_SECONDARY, fontsize=10)
    fig.suptitle("Success rate across checkpoints (one line per seed)",
                 fontsize=12, fontweight="bold", color=TEXT_PRIMARY)
    fig.tight_layout()
    return _save(fig, path)


def cost_vs_quality(summary: Sequence[dict[str, Any]], path: Path) -> Path:
    """Trainable parameters against success - the point of the whole sweep."""
    apply_style()
    params = np.array([max(r["trainable_parameters"], 1) for r in summary])
    success = np.array([r["success_rate_mean"] * 100 for r in summary])
    fig, ax = plt.subplots(figsize=(7.2, 4.8))
    ax.scatter(params, success, s=90, color=SERIES[0], edgecolor=SURFACE, linewidth=1.6,
               zorder=3)
    for r, p, s in zip(summary, params, success, strict=True):
        ax.annotate(r["arm"], (p, s), textcoords="offset points", xytext=(9, 4),
                    fontsize=9, color=TEXT_PRIMARY)
    ax.set_xscale("log")
    ax.set_xlabel("trainable parameters (log scale)")
    ax.set_ylabel("closed-loop success rate [%]")
    ax.set_xlim(params.min() * 0.45, params.max() * 3.2)
    ax.set_ylim(-4, max(104, success.max() * 1.2))
    ax.set_title("Adaptation cost versus task success")
    _despine(ax)
    return _save(fig, path)


def training_curves(records: Sequence[dict[str, Any]], path: Path, seed: int = 0) -> Path:
    """Training loss per arm (one seed), hues assigned in fixed order."""
    apply_style()
    fig, ax = plt.subplots(figsize=(8.6, 4.4))
    plotted = 0
    for rec in records:
        if rec["seed"] != seed:
            continue
        hist = rec.get("history") or {}
        steps, loss = hist.get("steps", []), hist.get("train_loss", [])
        if not steps:
            continue
        smooth = _smooth(np.asarray(loss, dtype=float), 21)
        ax.plot(steps, smooth, color=SERIES[plotted % len(SERIES)], label=rec["arm"])
        plotted += 1
    ax.set_xlabel("training step")
    ax.set_ylabel("training loss (smoothed)")
    ax.set_title(f"Fine-tuning loss by adaptation method (seed {seed})")
    if plotted:
        ax.legend(loc="upper right", ncols=2)
    _despine(ax)
    return _save(fig, path)


def per_dimension_error(offline: dict[str, Any], path: Path, label: str = "") -> Path:
    """Physical-unit error per action dimension for the best run."""
    apply_style()
    mae = offline.get("mae_physical", {})
    acc = offline.get("per_dimension_accuracy", {})
    names = list(mae)
    values = np.array([mae[n] for n in names])
    fig, ax = plt.subplots(figsize=(8.2, 3.8))
    bars = ax.bar(np.arange(len(names)), values, 0.62, color=SERIES[0],
                  edgecolor=SURFACE, linewidth=2)
    for i, (bar, name) in enumerate(zip(bars, names, strict=True)):
        if name in acc:
            ax.annotate(f"{acc[name] * 100:.0f}% exact", (i, bar.get_height()),
                        textcoords="offset points", xytext=(0, 5), ha="center",
                        fontsize=8, color=TEXT_SECONDARY)
    ax.set_xticks(np.arange(len(names)), names)
    ax.set_ylabel("mean absolute error [m or rad]")
    ax.set_title(f"Per-dimension action error{(' - ' + label) if label else ''}")
    ax.grid(axis="x", visible=False)
    _despine(ax)
    return _save(fig, path)


def _smooth(x: np.ndarray, window: int) -> np.ndarray:
    if x.size < window or window <= 1:
        return x
    kernel = np.ones(window) / window
    pad = window // 2
    padded = np.pad(x, (pad, pad), mode="edge")
    return np.convolve(padded, kernel, mode="same")[pad : pad + x.size]


def make_all(payload: dict[str, Any], out_dir: Path) -> list[Path]:
    """Render the full figure set from an ablations.json payload."""
    out_dir = Path(out_dir)
    summary = payload["summary"]
    records = payload["records"]
    # attach per-checkpoint curves in the shape success_vs_checkpoint expects
    flattened = []
    for rec in records:
        entry = dict(rec)
        entry["checkpoints"] = rec.get("checkpoints") or rec.get("evaluations") or []
        flattened.append(entry)
    expert = (payload.get("expert_reference") or {}).get("success_rate")
    paths = [
        success_by_arm(summary, records, out_dir / "success_by_arm.png", expert),
        cost_vs_quality(summary, out_dir / "cost_vs_quality.png"),
        success_vs_checkpoint(flattened, out_dir / "success_vs_checkpoint.png"),
        training_curves(records, out_dir / "training_curves.png"),
    ]
    best_arm = summary[0]["arm"] if summary else ""
    best_record = next((r for r in records if r["arm"] == best_arm), None)
    if best_record:
        paths.append(
            per_dimension_error(
                best_record["best"]["offline"],
                out_dir / "per_dimension_error.png",
                label=best_arm,
            )
        )
    return paths
