"""The one episode schema everything downstream agrees on.

LIBERO demonstrations are *variable length* (a demo is however many steps the
human teleoperator took) and the raw HDF5 files differ between suites in which
observation keys exist and what they are called.  Parsing therefore has to do
real work: pick the right keys, assemble a 7-DoF end-effector action vector,
check the arrays actually line up, and fail loudly when they do not.

Action layout (7 dimensions, OpenVLA's convention for a Franka end effector):

===  ==================  ===========================================
idx  name                meaning
===  ==================  ===========================================
0    ``dx``              end-effector translation along x  [m]
1    ``dy``              end-effector translation along y  [m]
2    ``dz``              end-effector translation along z  [m]
3    ``droll``           end-effector rotation about x    [rad]
4    ``dpitch``          end-effector rotation about y    [rad]
5    ``dyaw``            end-effector rotation about z    [rad]
6    ``gripper``         gripper command, -1 open / +1 closed
===  ==================  ===========================================
"""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

#: canonical action dimension names, in order
ACTION_DIMENSIONS: tuple[str, ...] = (
    "dx",
    "dy",
    "dz",
    "droll",
    "dpitch",
    "dyaw",
    "gripper",
)

ACTION_DIM = len(ACTION_DIMENSIONS)

#: index of the gripper dimension - treated separately almost everywhere,
#: because it is effectively binary while the other six are continuous
GRIPPER_INDEX = ACTION_DIMENSIONS.index("gripper")


class EpisodeValidationError(ValueError):
    """Raised when a parsed episode does not satisfy the schema."""


@dataclass
class Episode:
    """One demonstration, normalised onto the common schema.

    All time-major arrays share the same first dimension ``T``, which differs
    from episode to episode.
    """

    episode_id: str
    #: natural-language task description, e.g. "pick up the black bowl"
    instruction: str
    #: (T, 7) end-effector actions in physical units
    actions: np.ndarray
    #: (T, S) proprioceptive state (ee pose, gripper width, object poses)
    states: np.ndarray
    #: (T, H, W, 3) uint8 camera frames
    images: np.ndarray
    #: whether the demonstration reached the goal
    success: bool = True
    #: anything suite-specific worth keeping (suite name, source file, ...)
    metadata: dict[str, Any] = field(default_factory=dict)

    def __len__(self) -> int:
        return int(self.actions.shape[0])

    @property
    def length(self) -> int:
        return len(self)

    @property
    def image_shape(self) -> tuple[int, int, int]:
        return tuple(int(x) for x in self.images.shape[1:])  # type: ignore[return-value]

    def slice(self, start: int, stop: int) -> Episode:
        return Episode(
            episode_id=f"{self.episode_id}[{start}:{stop}]",
            instruction=self.instruction,
            actions=self.actions[start:stop],
            states=self.states[start:stop],
            images=self.images[start:stop],
            success=self.success,
            metadata=dict(self.metadata),
        )

    def summary(self) -> dict[str, Any]:
        return {
            "episode_id": self.episode_id,
            "instruction": self.instruction,
            "length": self.length,
            "image_shape": list(self.image_shape),
            "state_dim": int(self.states.shape[1]),
            "success": bool(self.success),
            **{f"meta_{k}": v for k, v in self.metadata.items()},
        }


def validate_episode(ep: Episode) -> Episode:
    """Check an episode against the schema; raise with a useful message."""
    if ep.actions.ndim != 2 or ep.actions.shape[1] != ACTION_DIM:
        raise EpisodeValidationError(
            f"{ep.episode_id}: actions must be (T, {ACTION_DIM}), got {ep.actions.shape}"
        )
    T = ep.actions.shape[0]
    if T == 0:
        raise EpisodeValidationError(f"{ep.episode_id}: empty episode")
    if ep.states.ndim != 2 or ep.states.shape[0] != T:
        raise EpisodeValidationError(
            f"{ep.episode_id}: states must be (T, S) with T={T}, got {ep.states.shape}"
        )
    if ep.images.ndim != 4 or ep.images.shape[0] != T or ep.images.shape[3] != 3:
        raise EpisodeValidationError(
            f"{ep.episode_id}: images must be (T, H, W, 3) with T={T}, got {ep.images.shape}"
        )
    if ep.images.dtype != np.uint8:
        raise EpisodeValidationError(
            f"{ep.episode_id}: images must be uint8, got {ep.images.dtype}"
        )
    if not np.isfinite(ep.actions).all():
        raise EpisodeValidationError(f"{ep.episode_id}: actions contain NaN/Inf")
    if not np.isfinite(ep.states).all():
        raise EpisodeValidationError(f"{ep.episode_id}: states contain NaN/Inf")
    if not ep.instruction or not ep.instruction.strip():
        raise EpisodeValidationError(f"{ep.episode_id}: empty language instruction")
    return ep


@dataclass
class EpisodeBatchStats:
    """Descriptive statistics over a set of episodes (used by `vla inspect`)."""

    n_episodes: int
    n_transitions: int
    min_length: int
    max_length: int
    mean_length: float
    instructions: list[str]
    image_shape: tuple[int, int, int]
    state_dim: int
    action_min: np.ndarray
    action_max: np.ndarray
    action_mean: np.ndarray
    action_std: np.ndarray

    def to_dict(self) -> dict[str, Any]:
        return {
            "n_episodes": self.n_episodes,
            "n_transitions": self.n_transitions,
            "length": {
                "min": self.min_length,
                "max": self.max_length,
                "mean": round(self.mean_length, 2),
            },
            "n_unique_instructions": len(set(self.instructions)),
            "image_shape": list(self.image_shape),
            "state_dim": self.state_dim,
            "action_stats": {
                name: {
                    "min": float(self.action_min[i]),
                    "max": float(self.action_max[i]),
                    "mean": float(self.action_mean[i]),
                    "std": float(self.action_std[i]),
                }
                for i, name in enumerate(ACTION_DIMENSIONS)
            },
        }


def describe(episodes: Sequence[Episode]) -> EpisodeBatchStats:
    if not episodes:
        raise ValueError("no episodes to describe")
    lengths = np.array([len(e) for e in episodes])
    actions = np.concatenate([e.actions for e in episodes], axis=0)
    return EpisodeBatchStats(
        n_episodes=len(episodes),
        n_transitions=int(lengths.sum()),
        min_length=int(lengths.min()),
        max_length=int(lengths.max()),
        mean_length=float(lengths.mean()),
        instructions=[e.instruction for e in episodes],
        image_shape=episodes[0].image_shape,
        state_dim=int(episodes[0].states.shape[1]),
        action_min=actions.min(axis=0),
        action_max=actions.max(axis=0),
        action_mean=actions.mean(axis=0),
        action_std=actions.std(axis=0),
    )
