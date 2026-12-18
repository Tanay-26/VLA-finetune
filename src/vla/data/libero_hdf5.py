"""Reading (and writing) LIBERO-format HDF5 demonstration files.

File layout, as produced by the LIBERO benchmark
------------------------------------------------

::

    <suite_task>_demo.hdf5
    └── data                              (attrs: problem_info, env_args, ...)
        ├── demo_0                        (attrs: num_samples, init_state, ...)
        │   ├── actions        (T, 7)     float, end-effector deltas
        │   ├── dones          (T,)
        │   ├── rewards        (T,)
        │   ├── states         (T, S)     simulator state
        │   └── obs
        │       ├── agentview_rgb     (T, H, W, 3) uint8
        │       ├── eye_in_hand_rgb   (T, H, W, 3) uint8
        │       ├── ee_states         (T, 6)
        │       ├── gripper_states    (T, 2)
        │       └── joint_states      (T, 7)
        ├── demo_1 ...

Three things make this more than a dictionary lookup, and the parser handles
all three:

1. **Variable length.** Every demo has its own ``T``; nothing may assume a
   common length.
2. **Key drift.** Suites differ in which observation keys exist and what they
   are called (``ee_states`` versus ``ee_pos`` + ``ee_ori``; ``agentview_rgb``
   versus ``agentview_image``).  The parser searches candidate names in order.
3. **Off-by-one observations.** Some exporters store ``T+1`` observations for
   ``T`` actions (the final observation after the last step).  Trailing frames
   are trimmed rather than silently mis-aligned.

The language instruction comes from ``data.attrs["problem_info"]`` when present,
then per-demo attributes, and finally from the filename, which LIBERO encodes as
``SCENE_the_task_in_words_demo.hdf5``.
"""
from __future__ import annotations

import json
import re
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any

import h5py
import numpy as np

from .schema import ACTION_DIM, Episode, validate_episode

#: candidate dataset names, searched in order
IMAGE_KEYS: tuple[str, ...] = (
    "agentview_rgb",
    "agentview_image",
    "frontview_rgb",
    "rgb",
    "image",
)
WRIST_IMAGE_KEYS: tuple[str, ...] = ("eye_in_hand_rgb", "eye_in_hand_image", "wrist_rgb")
STATE_KEYS: tuple[str, ...] = (
    "ee_states",
    "ee_pos",
    "ee_ori",
    "gripper_states",
    "joint_states",
    "robot_states",
    "state",
)


class LiberoParseError(ValueError):
    """Raised when an HDF5 file does not look like a LIBERO demonstration file."""


def _demo_sort_key(name: str) -> tuple[int, str]:
    """``demo_10`` must sort after ``demo_9``, not after ``demo_1``."""
    m = re.search(r"(\d+)$", name)
    return (int(m.group(1)) if m else 10**9, name)


def _first_present(group: h5py.Group, candidates: Sequence[str]) -> str | None:
    for key in candidates:
        if key in group:
            return key
    return None


def instruction_from_filename(path: str | Path) -> str:
    """``KITCHEN_SCENE1_put_the_bowl_on_the_plate_demo.hdf5`` -> a sentence."""
    stem = Path(path).stem
    stem = re.sub(r"_demo$", "", stem)
    stem = re.sub(r"^[A-Z0-9_]*SCENE\d*_", "", stem)
    words = stem.replace("_", " ").strip()
    return words or "complete the task"


def _decode(value: Any) -> Any:
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    if isinstance(value, np.generic):
        return value.item()
    return value


def _instruction(
    data_group: h5py.Group,
    demo_group: h5py.Group,
    path: str | Path,
    override: str | None = None,
) -> str:
    if override:
        return override
    for group in (demo_group, data_group):
        for key in ("language_instruction", "instruction", "task_description"):
            if key in group.attrs:
                text = _decode(group.attrs[key])
                if text:
                    return str(text)
        if "problem_info" in group.attrs:
            try:
                info = json.loads(_decode(group.attrs["problem_info"]))
            except (json.JSONDecodeError, TypeError):
                info = {}
            text = info.get("language_instruction") or info.get("language")
            if text:
                return str(text).strip('"')
    return instruction_from_filename(path)


def _resize_frames(frames: np.ndarray, size: int | None) -> np.ndarray:
    """Resize (T, H, W, 3) uint8 frames to (T, size, size, 3) if requested."""
    if size is None or (frames.shape[1] == size and frames.shape[2] == size):
        return frames
    from PIL import Image

    out = np.empty((frames.shape[0], size, size, 3), dtype=np.uint8)
    for i, frame in enumerate(frames):
        out[i] = np.asarray(
            Image.fromarray(frame).resize((size, size), Image.BILINEAR), dtype=np.uint8
        )
    return out


def _collect_state(obs: h5py.Group, n_steps: int) -> np.ndarray:
    """Concatenate whichever proprioceptive keys this suite happens to have."""
    pieces: list[np.ndarray] = []
    for key in STATE_KEYS:
        if key in obs:
            arr = np.asarray(obs[key][:], dtype=np.float32)
            if arr.ndim == 1:
                arr = arr[:, None]
            pieces.append(arr[:n_steps])
    if not pieces:
        return np.zeros((n_steps, 1), dtype=np.float32)
    width = min(p.shape[0] for p in pieces)
    return np.concatenate([p[:width] for p in pieces], axis=1)[:n_steps]


def parse_demo(
    data_group: h5py.Group,
    demo_name: str,
    path: str | Path,
    image_size: int | None = None,
    camera: str | None = None,
    instruction: str | None = None,
) -> Episode:
    """Parse one ``demo_*`` group into an :class:`~vla.data.schema.Episode`."""
    demo = data_group[demo_name]
    if "actions" not in demo:
        raise LiberoParseError(f"{path}:{demo_name} has no 'actions' dataset")
    actions = np.asarray(demo["actions"][:], dtype=np.float32)
    if actions.ndim != 2:
        raise LiberoParseError(
            f"{path}:{demo_name} actions must be 2-D, got {actions.shape}"
        )
    if actions.shape[1] < ACTION_DIM:
        raise LiberoParseError(
            f"{path}:{demo_name} expected >= {ACTION_DIM} action dimensions, "
            f"got {actions.shape[1]}"
        )
    actions = actions[:, :ACTION_DIM]
    n_steps = actions.shape[0]

    if "obs" not in demo:
        raise LiberoParseError(f"{path}:{demo_name} has no 'obs' group")
    obs = demo["obs"]
    image_key = camera or _first_present(obs, IMAGE_KEYS)
    if image_key is None or image_key not in obs:
        raise LiberoParseError(
            f"{path}:{demo_name} has no camera stream "
            f"(looked for {camera or list(IMAGE_KEYS)})"
        )
    frames = np.asarray(obs[image_key][:n_steps], dtype=np.uint8)
    if frames.shape[0] < n_steps:
        raise LiberoParseError(
            f"{path}:{demo_name} has {frames.shape[0]} frames for {n_steps} actions"
        )
    frames = _resize_frames(frames, image_size)
    states = _collect_state(obs, n_steps)

    success = True
    if "dones" in demo:
        success = bool(np.any(np.asarray(demo["dones"][:]) > 0))
    elif "rewards" in demo:
        success = bool(np.any(np.asarray(demo["rewards"][:]) > 0))

    episode = Episode(
        episode_id=f"{Path(path).stem}/{demo_name}",
        instruction=_instruction(data_group, demo, path, instruction),
        actions=actions,
        states=states,
        images=frames,
        success=success,
        metadata={
            "source_file": str(path),
            "demo": demo_name,
            "camera": image_key,
            "raw_length": int(n_steps),
        },
    )
    return validate_episode(episode)


def load_hdf5(
    path: str | Path,
    image_size: int | None = None,
    camera: str | None = None,
    max_episodes: int | None = None,
    instruction: str | None = None,
) -> list[Episode]:
    """Parse every demonstration in one LIBERO HDF5 file."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"no such HDF5 file: {path}")
    episodes: list[Episode] = []
    with h5py.File(path, "r") as fh:
        if "data" not in fh:
            raise LiberoParseError(f"{path}: expected a top-level 'data' group")
        data = fh["data"]
        names = sorted(
            (k for k in data.keys() if isinstance(data[k], h5py.Group)),
            key=_demo_sort_key,
        )
        if not names:
            raise LiberoParseError(f"{path}: 'data' contains no demo groups")
        for name in names[: max_episodes or len(names)]:
            episodes.append(
                parse_demo(data, name, path, image_size, camera, instruction)
            )
    return episodes


def load_directory(
    root: str | Path,
    image_size: int | None = None,
    camera: str | None = None,
    max_episodes_per_file: int | None = None,
    pattern: str = "*.hdf5",
) -> list[Episode]:
    """Parse every HDF5 file under ``root`` (sorted, so loading is deterministic)."""
    root = Path(root)
    if not root.exists():
        raise FileNotFoundError(f"no such dataset directory: {root}")
    files = sorted(root.rglob(pattern))
    if not files:
        raise FileNotFoundError(f"no files matching '{pattern}' under {root}")
    episodes: list[Episode] = []
    for file in files:
        episodes.extend(load_hdf5(file, image_size, camera, max_episodes_per_file))
    return episodes


def write_hdf5(
    path: str | Path,
    episodes: Iterable[Episode],
    suite: str = "synthetic",
    compression: str | None = "gzip",
) -> Path:
    """Write episodes back out in the LIBERO layout.

    Used by the synthetic data generator, which means the parser above is
    exercised on real files rather than on in-memory objects.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    episodes = list(episodes)
    if not episodes:
        raise ValueError("refusing to write an empty dataset")
    with h5py.File(path, "w") as fh:
        data = fh.create_group("data")
        data.attrs["problem_info"] = json.dumps(
            {
                "problem_name": suite,
                "language_instruction": episodes[0].instruction,
                "domain_name": "pick_place",
            }
        )
        data.attrs["env_args"] = json.dumps({"env_name": suite, "type": "proxy"})
        data.attrs["total"] = int(sum(len(e) for e in episodes))
        for i, ep in enumerate(episodes):
            grp = data.create_group(f"demo_{i}")
            grp.attrs["num_samples"] = len(ep)
            grp.attrs["language_instruction"] = ep.instruction
            grp.attrs["success"] = bool(ep.success)
            grp.create_dataset("actions", data=ep.actions.astype(np.float32))
            dones = np.zeros(len(ep), dtype=np.int64)
            if ep.success:
                dones[-1] = 1
            grp.create_dataset("dones", data=dones)
            grp.create_dataset("rewards", data=dones.astype(np.float32))
            grp.create_dataset("states", data=ep.states.astype(np.float32))
            obs = grp.create_group("obs")
            obs.create_dataset(
                "agentview_rgb", data=ep.images, compression=compression, dtype="uint8"
            )
            obs.create_dataset("ee_states", data=ep.states[:, :6].astype(np.float32))
            obs.create_dataset(
                "gripper_states", data=ep.states[:, 6:7].astype(np.float32)
            )
    return path


def summarise_file(path: str | Path) -> dict[str, Any]:
    """Lightweight peek used by `vla inspect` - does not load the images."""
    path = Path(path)
    with h5py.File(path, "r") as fh:
        data = fh["data"]
        demos = sorted(
            (k for k in data.keys() if isinstance(data[k], h5py.Group)),
            key=_demo_sort_key,
        )
        lengths = [int(data[d]["actions"].shape[0]) for d in demos]
        obs_keys = sorted(data[demos[0]]["obs"].keys()) if demos else []
    return {
        "file": str(path),
        "n_demos": len(demos),
        "transitions": int(sum(lengths)),
        "length_min": min(lengths) if lengths else 0,
        "length_max": max(lengths) if lengths else 0,
        "obs_keys": obs_keys,
    }
