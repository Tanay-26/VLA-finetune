"""Per-dimension action normalisation.

Why per-dimension, and why percentiles
--------------------------------------
A 7-DoF end-effector action mixes units: translations are centimetres,
rotations are radians, and the gripper is a binary flag.  Left raw, the
translation dimensions dominate every loss and every discretisation bucket, and
the gripper - the dimension that decides whether the task succeeds at all -
contributes almost nothing.

OpenVLA normalises each dimension independently onto [-1, 1] using the **1st and
99th percentile** of the training data rather than min/max, so that a single
outlier demonstration cannot squash the useful range.  This module does the
same, with two extra details that matter in practice:

* the **gripper dimension is passed through** as a sign (-1 / +1) instead of
  being percentile-scaled, because percentile scaling of an almost-binary
  variable produces meaningless intermediate values;
* a dimension whose range collapses (constant across the dataset) is detected
  and left unscaled instead of dividing by ~0.

The statistics are computed on the **training split only** and saved to JSON, so
evaluation and inference reuse exactly the numbers training saw.
"""
from __future__ import annotations

import json
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .schema import ACTION_DIM, ACTION_DIMENSIONS, GRIPPER_INDEX, Episode

_EPS = 1e-6


@dataclass
class NormalizationStats:
    """Per-dimension statistics, saved alongside every checkpoint."""

    low: np.ndarray            # (7,) q01 per dimension
    high: np.ndarray           # (7,) q99 per dimension
    mean: np.ndarray           # (7,) informational
    std: np.ndarray            # (7,) informational
    n_transitions: int
    percentile: float = 1.0
    #: dimensions passed through unscaled (binary or constant)
    passthrough: tuple[int, ...] = (GRIPPER_INDEX,)

    def to_dict(self) -> dict[str, object]:
        return {
            "dimensions": list(ACTION_DIMENSIONS),
            "low": self.low.tolist(),
            "high": self.high.tolist(),
            "mean": self.mean.tolist(),
            "std": self.std.tolist(),
            "n_transitions": int(self.n_transitions),
            "percentile": float(self.percentile),
            "passthrough": list(self.passthrough),
        }

    @classmethod
    def from_dict(cls, raw: dict[str, object]) -> NormalizationStats:
        return cls(
            low=np.asarray(raw["low"], dtype=np.float32),
            high=np.asarray(raw["high"], dtype=np.float32),
            mean=np.asarray(raw["mean"], dtype=np.float32),
            std=np.asarray(raw["std"], dtype=np.float32),
            n_transitions=int(raw["n_transitions"]),
            percentile=float(raw.get("percentile", 1.0)),
            passthrough=tuple(int(i) for i in raw.get("passthrough", (GRIPPER_INDEX,))),
        )


class ActionNormalizer:
    """Maps physical actions onto [-1, 1] per dimension, and back."""

    def __init__(self, stats: NormalizationStats) -> None:
        self.stats = stats
        self._span = np.maximum(stats.high - stats.low, _EPS).astype(np.float32)
        #: dimensions whose range collapsed - scaling them would amplify noise
        self._degenerate = (stats.high - stats.low) < _EPS

    # ------------------------------------------------------------------ fit
    @classmethod
    def fit(
        cls,
        episodes: Iterable[Episode],
        percentile: float = 1.0,
        passthrough: Sequence[int] = (GRIPPER_INDEX,),
    ) -> ActionNormalizer:
        actions = np.concatenate([e.actions for e in episodes], axis=0).astype(np.float32)
        if actions.ndim != 2 or actions.shape[1] != ACTION_DIM:
            raise ValueError(f"expected (N, {ACTION_DIM}) actions, got {actions.shape}")
        if actions.shape[0] == 0:
            raise ValueError("cannot fit a normalizer on zero transitions")
        low = np.percentile(actions, percentile, axis=0).astype(np.float32)
        high = np.percentile(actions, 100.0 - percentile, axis=0).astype(np.float32)
        for i in passthrough:                      # keep the raw sign convention
            low[i], high[i] = -1.0, 1.0
        stats = NormalizationStats(
            low=low,
            high=high,
            mean=actions.mean(axis=0).astype(np.float32),
            std=actions.std(axis=0).astype(np.float32),
            n_transitions=int(actions.shape[0]),
            percentile=float(percentile),
            passthrough=tuple(int(i) for i in passthrough),
        )
        return cls(stats)

    # ------------------------------------------------------------- transform
    def normalize(self, actions: np.ndarray) -> np.ndarray:
        """Physical units -> [-1, 1] (values outside the percentile band clip)."""
        a = np.asarray(actions, dtype=np.float32)
        out = 2.0 * (a - self.stats.low) / self._span - 1.0
        out = np.where(self._degenerate, 0.0, out)
        for i in self.stats.passthrough:
            out[..., i] = np.sign(a[..., i])
        return np.clip(out, -1.0, 1.0).astype(np.float32)

    def denormalize(self, normalized: np.ndarray) -> np.ndarray:
        """[-1, 1] -> physical units."""
        z = np.clip(np.asarray(normalized, dtype=np.float32), -1.0, 1.0)
        out = (z + 1.0) / 2.0 * self._span + self.stats.low
        out = np.where(self._degenerate, self.stats.low, out)
        for i in self.stats.passthrough:
            out[..., i] = np.where(z[..., i] >= 0.0, 1.0, -1.0)
        return out.astype(np.float32)

    # -------------------------------------------------------------- storage
    def save(self, path: str | Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.stats.to_dict(), indent=2))
        return path

    @classmethod
    def load(cls, path: str | Path) -> ActionNormalizer:
        return cls(NormalizationStats.from_dict(json.loads(Path(path).read_text())))

    def describe(self) -> dict[str, dict[str, float]]:
        return {
            name: {
                "q01": float(self.stats.low[i]),
                "q99": float(self.stats.high[i]),
                "mean": float(self.stats.mean[i]),
                "std": float(self.stats.std[i]),
                "passthrough": i in self.stats.passthrough,
            }
            for i, name in enumerate(ACTION_DIMENSIONS)
        }
