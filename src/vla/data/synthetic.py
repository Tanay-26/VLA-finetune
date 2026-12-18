"""Generate a LIBERO-format demonstration dataset from the proxy environment.

The real LIBERO demonstrations are a multi-gigabyte download gated behind the
benchmark's own release.  Rather than ship a stub, this module runs the scripted
expert in :mod:`vla.envs.pickplace` and writes the result **in the LIBERO HDF5
layout**, so:

* the parser in :mod:`vla.data.libero_hdf5` is the same code path for both,
* episodes are genuinely variable length,
* every suite file carries its own language instruction,

and pointing the pipeline at real LIBERO files is a config change, not a code
change (``data.root: /path/to/libero/datasets``).
"""
from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import numpy as np

from ..envs.pickplace import PickPlaceEnv, rollout_expert
from .libero_hdf5 import write_hdf5
from .schema import Episode, validate_episode


def generate_episodes(
    n_episodes: int,
    seed: int = 0,
    image_size: int = 64,
    max_steps: int = 60,
    noise: float = 0.0006,
    exploration_noise: float = 0.012,
    seed_offset: int = 0,
    object_colors: Sequence[str] | None = None,
    target_colors: Sequence[str] | None = None,
) -> list[Episode]:
    """Roll the scripted expert ``n_episodes`` times with distinct seeds."""
    env = PickPlaceEnv(
        image_size=image_size,
        max_steps=max_steps,
        object_colors=object_colors,
        target_colors=target_colors,
    )
    episodes: list[Episode] = []
    for i in range(n_episodes):
        episode_seed = seed + seed_offset + i
        images, states, actions, success, task = rollout_expert(
            env, episode_seed, noise, exploration_noise=exploration_noise
        )
        episodes.append(
            validate_episode(
                Episode(
                    episode_id=f"synthetic/demo_{episode_seed}",
                    instruction=task.instruction,
                    actions=np.asarray(actions, dtype=np.float32),
                    states=np.asarray(states, dtype=np.float32),
                    images=np.asarray(images, dtype=np.uint8),
                    success=success,
                    metadata={
                        "seed": episode_seed,
                        "object_color": task.object_color,
                        "target_color": task.target_color,
                    },
                )
            )
        )
    return episodes


def _suite_name(episodes: Sequence[Episode]) -> str:
    colors = sorted({str(e.metadata.get("object_color", "mixed")) for e in episodes})
    return "PICKPLACE_" + "_".join(colors)


def build_dataset(
    out_dir: str | Path,
    n_train: int = 160,
    n_val: int = 24,
    n_test: int = 24,
    seed: int = 0,
    image_size: int = 64,
    max_steps: int = 60,
    noise: float = 0.0006,
    exploration_noise: float = 0.012,
    episodes_per_file: int = 40,
    object_colors: Sequence[str] | None = None,
    target_colors: Sequence[str] | None = None,
    verbose: bool = True,
) -> dict[str, list[Path]]:
    """Write train/val/test HDF5 files; splits never share an episode seed.

    Returns a mapping ``split -> [file paths]``.
    """
    out_dir = Path(out_dir)
    written: dict[str, list[Path]] = {}
    offset = 0
    for split, count in (("train", n_train), ("val", n_val), ("test", n_test)):
        if count <= 0:
            written[split] = []
            continue
        episodes = generate_episodes(
            count,
            seed=seed,
            image_size=image_size,
            max_steps=max_steps,
            noise=noise,
            exploration_noise=exploration_noise,
            seed_offset=offset,
            object_colors=object_colors,
            target_colors=target_colors,
        )
        offset += count
        split_dir = out_dir / split
        paths: list[Path] = []
        for start in range(0, len(episodes), episodes_per_file):
            chunk = episodes[start : start + episodes_per_file]
            name = f"{_suite_name(chunk)}_part{start // episodes_per_file}_demo.hdf5"
            paths.append(write_hdf5(split_dir / name, chunk, suite=_suite_name(chunk)))
        written[split] = paths
        if verbose:
            lengths = [len(e) for e in episodes]
            n_success = sum(e.success for e in episodes)
            print(
                f"[data] {split:>5}: {len(episodes)} episodes, "
                f"{sum(lengths)} transitions, length {min(lengths)}-{max(lengths)}, "
                f"{n_success}/{len(episodes)} successful -> {len(paths)} file(s)"
            )
    return written




