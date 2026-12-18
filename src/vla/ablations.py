"""The LoRA ablation sweep.

What is being compared
----------------------
Every run starts from the **same pre-trained base VLA** and fine-tunes it on a
task distribution the base model never saw (different block colours, different
pad, therefore different instructions).  Only the adaptation method changes:

================  ==========================================================
arm               what trains
================  ==========================================================
``full``          every parameter (upper bound on quality, 100 % of the cost)
``frozen``        decoder frozen; vision tower + projector + head train
``head``          the LM head alone (a floor)
``lora r4/8/16``  rank-r adapters on the decoder's attention projections
``lora +mlp``     adapters on attention *and* MLP projections
================  ==========================================================

Each arm runs over several **seeds**, and every run is scored at every
**checkpoint**, so the table reports mean ± spread rather than one number from
one lucky step - with ten-minute runs, seed noise is the easiest way to claim
an improvement that is not there.
"""
from __future__ import annotations

import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from .config import RunConfig
from .pipeline import DataBundle, build_data, evaluate_run, train_run
from .utils import write_json


@dataclass
class Arm:
    """One cell of the sweep: a label plus config overrides."""

    label: str
    overrides: dict[str, Any] = field(default_factory=dict)

    def slug(self) -> str:
        return (
            self.label.replace(" ", "_")
            .replace("+", "plus")
            .replace("[", "")
            .replace("]", "")
        )


def default_arms() -> list[Arm]:
    return [
        Arm("full fine-tune", {"lora.regime": "full"}),
        Arm("frozen decoder", {"lora.regime": "frozen"}),
        Arm("head only", {"lora.regime": "head"}),
        Arm("lora r4", {"lora.regime": "lora", "lora.rank": 4, "lora.alpha": 8}),
        Arm("lora r8", {"lora.regime": "lora", "lora.rank": 8, "lora.alpha": 16}),
        Arm("lora r16", {"lora.regime": "lora", "lora.rank": 16, "lora.alpha": 32}),
        Arm(
            "lora r8 +vision",
            {
                "lora.regime": "lora",
                "lora.rank": 8,
                "lora.alpha": 16,
                # the vision tower only ever saw the pre-training colours, so
                # this arm asks whether decoder-only adaptation is the limit
                "lora.train_vision": True,
            },
        ),
        Arm(
            "lora r8 +mlp",
            {
                "lora.regime": "lora",
                "lora.rank": 8,
                "lora.alpha": 16,
                "lora.target_modules": ["c_attn", "c_fc", "c_proj"],
            },
        ),
    ]


@dataclass
class RunRecord:
    arm: str
    seed: int
    run_name: str
    trainable_parameters: int
    total_parameters: int
    train_seconds: float
    best: dict[str, Any]
    final: dict[str, Any]
    history: dict[str, Any]
    #: every checkpoint's scores, so quality-across-training is plottable
    checkpoints: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "arm": self.arm,
            "seed": self.seed,
            "run_name": self.run_name,
            "trainable_parameters": self.trainable_parameters,
            "total_parameters": self.total_parameters,
            "train_seconds": self.train_seconds,
            "best": self.best,
            "final": self.final,
            "history": self.history,
            "checkpoints": self.checkpoints,
        }


def run_sweep(
    base: RunConfig,
    arms: Sequence[Arm] | None = None,
    seeds: Sequence[int] = (0, 1),
    bundle: DataBundle | None = None,
    verbose: bool = True,
) -> dict[str, Any]:
    """Train and evaluate every (arm, seed) pair and aggregate the results.

    The dataset bundle is built **once** and shared: re-parsing per run would
    be wasteful, and re-fitting the normaliser per run would mean different
    arms were scored against slightly different action scales.
    """
    arms = list(arms or default_arms())
    bundle = bundle or build_data(base, verbose=verbose)
    records: list[RunRecord] = []
    started = time.time()

    for arm in arms:
        for seed in seeds:
            name = f"{base.name}_{arm.slug()}_s{seed}"
            overrides = dict(arm.overrides)
            overrides["train.seed"] = int(seed)
            overrides["name"] = name
            if base.wandb.group is None:
                overrides["wandb.group"] = base.name
            cfg = base.with_overrides(overrides)
            if verbose:
                print(f"\n=== {arm.label} | seed {seed} -> {name} ===")
            t0 = time.time()
            _, history = train_run(cfg, bundle=bundle, verbose=verbose)
            elapsed = time.time() - t0
            evaluation = evaluate_run(cfg, bundle=bundle, verbose=verbose)
            params = _read_parameters(cfg.run_dir)
            records.append(
                RunRecord(
                    arm=arm.label,
                    seed=int(seed),
                    run_name=name,
                    trainable_parameters=params.get("trainable_parameters", 0),
                    total_parameters=params.get("total_parameters", 0),
                    train_seconds=elapsed,
                    best=evaluation["best"],
                    final=evaluation["final"],
                    history=history.to_dict(),
                    checkpoints=evaluation["checkpoints"],
                )
            )

    summary = aggregate(records)
    payload = {
        "base_run": base.name,
        "arms": [a.label for a in arms],
        "seeds": list(int(s) for s in seeds),
        "wall_clock_s": time.time() - started,
        "records": [r.to_dict() for r in records],
        "summary": summary,
        "expert_reference": _expert_reference(base),
    }
    out_dir = base.resolve(base.out_dir) / base.name
    write_json(out_dir / "ablations.json", payload)
    if verbose:
        print()
        print(format_table(summary))
        print(f"\n[ablate] {len(records)} runs in {payload['wall_clock_s'] / 60:.1f} min")
        print(f"[ablate] results -> {out_dir / 'ablations.json'}")
    return payload


def _read_parameters(run_dir: Path) -> dict[str, Any]:
    path = Path(run_dir) / "parameters.json"
    if not path.exists():
        return {}
    import json

    return json.loads(path.read_text())


def _expert_reference(base: RunConfig) -> dict[str, float]:
    from .evaluate import evaluation_seeds, expert_reference

    return expert_reference(
        evaluation_seeds(base.eval.n_rollouts, base.eval.rollout_seed_offset),
        image_size=base.data.image_size,
        max_steps=base.eval.max_rollout_steps,
        object_colors=base.data.object_colors,
        target_colors=base.data.target_colors,
    )


def aggregate(records: Sequence[RunRecord]) -> list[dict[str, Any]]:
    """Mean and spread per arm, over seeds, using each run's best checkpoint."""
    rows: list[dict[str, Any]] = []
    for arm in dict.fromkeys(r.arm for r in records):
        group = [r for r in records if r.arm == arm]
        success = np.array([r.best["rollout"]["success_rate"] for r in group])
        token = np.array([r.best["offline"]["token_accuracy"] for r in group])
        exact = np.array([r.best["offline"]["exact_match"] for r in group])
        final_success = np.array([r.final["rollout"]["success_rate"] for r in group])
        rows.append(
            {
                "arm": arm,
                "n_seeds": len(group),
                "trainable_parameters": int(group[0].trainable_parameters),
                "trainable_fraction": float(
                    group[0].trainable_parameters / max(group[0].total_parameters, 1)
                ),
                "success_rate_mean": float(success.mean()),
                "success_rate_std": float(success.std()),
                "success_rate_min": float(success.min()),
                "success_rate_max": float(success.max()),
                "final_success_rate_mean": float(final_success.mean()),
                "token_accuracy_mean": float(token.mean()),
                "token_accuracy_std": float(token.std()),
                "exact_match_mean": float(exact.mean()),
                "train_seconds_mean": float(np.mean([r.train_seconds for r in group])),
            }
        )
    return sorted(rows, key=lambda r: -r["success_rate_mean"])


def format_table(summary: Sequence[dict[str, Any]]) -> str:
    """Plain-text version of the headline table."""
    header = (
        f"{'arm':<16}{'trainable':>12}{'%':>7}"
        f"{'success':>18}{'token acc':>14}{'exact':>9}{'train s':>9}"
    )
    lines = [header, "-" * len(header)]
    for row in summary:
        lines.append(
            f"{row['arm']:<16}"
            f"{row['trainable_parameters']:>12,}"
            f"{row['trainable_fraction'] * 100:>6.1f}%"
            f"{row['success_rate_mean'] * 100:>12.1f}% "
            f"±{row['success_rate_std'] * 100:>4.1f}"
            f"{row['token_accuracy_mean'] * 100:>13.1f}%"
            f"{row['exact_match_mean'] * 100:>8.1f}%"
            f"{row['train_seconds_mean']:>9.0f}"
        )
    return "\n".join(lines)
