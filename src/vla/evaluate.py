"""The OpenVLA evaluation protocol.

OpenVLA reports LIBERO results as **closed-loop success rate over a fixed set
of evaluation episodes**, with the policy acting greedily, one action per step,
no action chunking, and the same episodes used for every model compared.  That
is reproduced here, on top of a second, cheaper offline layer:

**Offline metrics** (teacher forcing, held-out transitions)
    * ``token_accuracy`` - fraction of the 7 action tokens predicted exactly;
    * ``exact_match`` - fraction of transitions where *all* 7 are right;
    * ``mae_physical`` - mean absolute error per dimension, back in metres and
      radians, which is the number a robotics reviewer actually reads;
    * ``gripper_accuracy`` - the binary dimension on its own, because it is
      scored trivially by token accuracy yet decides whether a task succeeds.

**Closed-loop metrics** (rollouts)
    * ``success_rate`` over fixed seeds disjoint from the training seeds;
    * ``mean_steps`` to success, and the final object-to-target distance.

Offline accuracy and closed-loop success disagree in the usual way - a policy
can imitate most actions well and still never finish the task - which is
precisely why both are reported.
"""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader

from .data.dataset import preprocess_observation
from .data.normalizer import ActionNormalizer
from .data.schema import ACTION_DIMENSIONS, GRIPPER_INDEX
from .data.tokenizer import ActionTokenizer
from .envs.pickplace import PickPlaceEnv
from .utils import pick_device


@dataclass
class OfflineMetrics:
    token_accuracy: float
    exact_match: float
    gripper_accuracy: float
    mae_normalized: float
    mae_physical: dict[str, float]
    n_transitions: int
    #: per-dimension token accuracy - reported because a planar task leaves
    #: roll and pitch constant, and an aggregate number would hide that two of
    #: the seven dimensions are free
    per_dimension_accuracy: dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "token_accuracy": self.token_accuracy,
            "exact_match": self.exact_match,
            "gripper_accuracy": self.gripper_accuracy,
            "mae_normalized": self.mae_normalized,
            "mae_physical": self.mae_physical,
            "per_dimension_accuracy": self.per_dimension_accuracy,
            "n_transitions": self.n_transitions,
        }


@dataclass
class RolloutMetrics:
    success_rate: float
    n_episodes: int
    mean_steps: float
    mean_final_distance: float
    grasp_rate: float
    per_episode: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "success_rate": self.success_rate,
            "n_episodes": self.n_episodes,
            "mean_steps": self.mean_steps,
            "mean_final_distance": self.mean_final_distance,
            "grasp_rate": self.grasp_rate,
            "per_episode": self.per_episode,
        }


@torch.no_grad()
def offline_metrics(
    model,
    loader: DataLoader,
    normalizer: ActionNormalizer,
    action_tokenizer: ActionTokenizer,
    device: torch.device | None = None,
    max_batches: int | None = None,
) -> OfflineMetrics:
    """Teacher-forced accuracy plus physical-unit error on held-out transitions."""
    device = device or pick_device("auto")
    model = model.to(device)
    model.eval()

    n_correct = n_tokens = n_exact = n_rows = n_grip = 0
    per_dim_hits = np.zeros(len(ACTION_DIMENSIONS), dtype=np.int64)
    abs_err_norm: list[np.ndarray] = []
    abs_err_phys: list[np.ndarray] = []

    for i, batch in enumerate(loader):
        if max_batches is not None and i >= max_batches:
            break
        batch = {k: v.to(device) for k, v in batch.items()}
        target_tokens = batch["action_tokens"]
        out = model(batch["image"], batch["text_ids"], batch["text_mask"], target_tokens)
        n_act = target_tokens.shape[1]
        pred_tokens = out.logits[:, -n_act - 1 : -1, :].argmax(dim=-1)

        hits = pred_tokens == target_tokens
        n_correct += int(hits.sum())
        n_tokens += int(hits.numel())
        n_exact += int(hits.all(dim=1).sum())
        n_grip += int(hits[:, GRIPPER_INDEX].sum())
        n_rows += int(hits.shape[0])
        per_dim_hits += hits.sum(dim=0).cpu().numpy().astype(np.int64)

        pred_norm = action_tokenizer.decode(pred_tokens.cpu().numpy())
        true_norm = batch["action_normalized"].cpu().numpy()
        abs_err_norm.append(np.abs(pred_norm - true_norm))
        abs_err_phys.append(
            np.abs(
                normalizer.denormalize(pred_norm) - batch["action"].cpu().numpy()
            )
        )

    if n_rows == 0:
        raise ValueError("no transitions to evaluate")
    err_phys = np.concatenate(abs_err_phys, axis=0).mean(axis=0)
    return OfflineMetrics(
        token_accuracy=n_correct / max(n_tokens, 1),
        exact_match=n_exact / max(n_rows, 1),
        gripper_accuracy=n_grip / max(n_rows, 1),
        mae_normalized=float(np.concatenate(abs_err_norm, axis=0).mean()),
        mae_physical={
            name: float(err_phys[i]) for i, name in enumerate(ACTION_DIMENSIONS)
        },
        n_transitions=n_rows,
        per_dimension_accuracy={
            name: float(per_dim_hits[i] / max(n_rows, 1))
            for i, name in enumerate(ACTION_DIMENSIONS)
        },
    )


@torch.no_grad()
def rollout_policy(
    model,
    normalizer: ActionNormalizer,
    action_tokenizer: ActionTokenizer,
    text_tokenizer,
    seeds: Sequence[int],
    image_size: int = 64,
    max_steps: int = 60,
    max_text_tokens: int = 16,
    device: torch.device | None = None,
    chunk_size: int = 32,
    object_colors: Sequence[str] | None = None,
    target_colors: Sequence[str] | None = None,
) -> RolloutMetrics:
    """Closed-loop evaluation: one greedy action per step until success or timeout.

    Episodes are stepped **in lockstep as a batch**: the environments are pure
    NumPy and cheap, the policy forward pass is not, so running `chunk_size`
    episodes together turns one forward per episode-step into one forward per
    step for the whole chunk.  Episodes that finish early are masked out and
    keep their first terminal result, so batching cannot change any episode's
    outcome - only how long the evaluation takes.
    """
    device = device or pick_device("auto")
    model = model.to(device)
    model.eval()

    records: list[dict[str, Any]] = []
    seeds = [int(s) for s in seeds]
    for start in range(0, len(seeds), max(int(chunk_size), 1)):
        chunk = seeds[start : start + max(int(chunk_size), 1)]
        envs = [
            PickPlaceEnv(
                image_size=image_size,
                max_steps=max_steps,
                object_colors=object_colors,
                target_colors=target_colors,
            )
            for _ in chunk
        ]
        observations = [env.reset(seed=seed) for env, seed in zip(envs, chunk, strict=True)]
        instructions = [env.task.instruction for env in envs]  # type: ignore[union-attr]
        active = [True] * len(chunk)
        state = [
            {
                "seed": seed,
                "success": False,
                "steps": 0,
                "grasped": False,
                "final_distance": float("nan"),
                "instruction": instructions[i],
            }
            for i, seed in enumerate(chunk)
        ]

        for _ in range(max_steps):
            live = [i for i, flag in enumerate(active) if flag]
            if not live:
                break
            batch = _batch_observations(
                [observations[i]["image"] for i in live],
                [instructions[i] for i in live],
                text_tokenizer,
                max_text_tokens,
                device,
            )
            tokens = model.predict_action_tokens(
                batch["image"], batch["text_ids"], batch["text_mask"]
            )
            normalized = action_tokenizer.decode(tokens.cpu().numpy())
            actions = normalizer.denormalize(normalized)

            for row, i in enumerate(live):
                result = envs[i].step(actions[row])
                observations[i] = result.observation
                state[i]["grasped"] = state[i]["grasped"] or bool(
                    result.info.get("holding", False)
                )
                state[i]["final_distance"] = float(
                    result.info.get("distance_to_target", state[i]["final_distance"])
                )
                state[i]["steps"] = int(result.info.get("steps", state[i]["steps"] + 1))
                if result.terminated or result.truncated:
                    state[i]["success"] = bool(envs[i].success())
                    active[i] = False
        records.extend(state)

    successes = [r["success"] for r in records]
    return RolloutMetrics(
        success_rate=float(np.mean(successes)) if records else 0.0,
        n_episodes=len(records),
        mean_steps=float(np.mean([r["steps"] for r in records])) if records else 0.0,
        mean_final_distance=float(np.mean([r["final_distance"] for r in records]))
        if records
        else float("nan"),
        grasp_rate=float(np.mean([r["grasped"] for r in records])) if records else 0.0,
        per_episode=records,
    )


def _batch_observations(
    images: Sequence[np.ndarray],
    instructions: Sequence[str],
    text_tokenizer,
    max_text_tokens: int,
    device: torch.device,
) -> dict[str, torch.Tensor]:
    """Stack single-observation preprocessing into one batch."""
    singles = [
        preprocess_observation(img, text, text_tokenizer, max_text_tokens, None)
        for img, text in zip(images, instructions, strict=True)
    ]
    return {
        key: torch.cat([s[key] for s in singles], dim=0).to(device) for key in singles[0]
    }


def evaluation_seeds(n: int, offset: int = 10_000) -> list[int]:
    """Fixed evaluation seeds - identical for every checkpoint and every run."""
    return [int(offset) + i for i in range(int(n))]


@dataclass
class CheckpointEvaluation:
    step: int
    offline: OfflineMetrics
    rollout: RolloutMetrics

    def to_dict(self) -> dict[str, Any]:
        return {
            "step": self.step,
            "offline": self.offline.to_dict(),
            "rollout": self.rollout.to_dict(),
        }


def evaluate_checkpoints(
    checkpoints: Sequence[Path],
    loader: DataLoader,
    normalizer: ActionNormalizer,
    action_tokenizer: ActionTokenizer,
    text_tokenizer,
    seeds: Sequence[int],
    image_size: int = 64,
    max_steps: int = 60,
    max_text_tokens: int = 16,
    device: torch.device | None = None,
    verbose: bool = True,
    object_colors: Sequence[str] | None = None,
    target_colors: Sequence[str] | None = None,
) -> list[CheckpointEvaluation]:
    """Score every checkpoint with both protocols - the 'across checkpoints' axis."""
    from .train import load_checkpoint

    device = device or pick_device("auto")
    out: list[CheckpointEvaluation] = []
    for path in checkpoints:
        step = int(Path(path).stem.split("_")[-1])
        model = load_checkpoint(path, device=device)
        offline = offline_metrics(model, loader, normalizer, action_tokenizer, device)
        rollout = rollout_policy(
            model,
            normalizer,
            action_tokenizer,
            text_tokenizer,
            seeds,
            image_size=image_size,
            max_steps=max_steps,
            max_text_tokens=max_text_tokens,
            device=device,
            object_colors=object_colors,
            target_colors=target_colors,
        )
        out.append(CheckpointEvaluation(step=step, offline=offline, rollout=rollout))
        if verbose:
            print(
                f"  step {step:>6}: token acc {offline.token_accuracy * 100:5.1f}%  "
                f"exact {offline.exact_match * 100:5.1f}%  "
                f"success {rollout.success_rate * 100:5.1f}%  "
                f"grasp {rollout.grasp_rate * 100:5.1f}%"
            )
    return out


def best_checkpoint(evaluations: Sequence[CheckpointEvaluation]) -> CheckpointEvaluation:
    """Best by closed-loop success, ties broken by offline exact match."""
    if not evaluations:
        raise ValueError("no checkpoint evaluations")
    return max(
        evaluations,
        key=lambda e: (e.rollout.success_rate, e.offline.exact_match),
    )


def expert_reference(
    seeds: Sequence[int],
    image_size: int = 64,
    max_steps: int = 60,
    object_colors: Sequence[str] | None = None,
    target_colors: Sequence[str] | None = None,
) -> dict[str, float]:
    """Scripted-expert success on the same seeds - the ceiling for this task."""
    from .envs.pickplace import rollout_expert

    env = PickPlaceEnv(
        image_size=image_size,
        max_steps=max_steps,
        object_colors=object_colors,
        target_colors=target_colors,
    )
    results = [rollout_expert(env, int(s))[3] for s in seeds]
    return {"success_rate": float(np.mean(results)), "n_episodes": len(results)}
