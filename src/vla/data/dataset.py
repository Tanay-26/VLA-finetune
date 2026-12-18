"""Torch dataset and collation.

One training example is a single *transition*: the camera frame and the
language instruction at step t, and the action the demonstrator took at step t.
Episodes are flattened into transitions up front, with an index that remembers
which episode and step each sample came from, so evaluation can report
per-episode numbers without re-parsing anything.

Splitting is **by episode**, never by transition: consecutive frames inside one
demonstration are near-duplicates, and splitting at the transition level would
leak almost-identical frames between train and test and inflate every metric.
"""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from .normalizer import ActionNormalizer
from .schema import ACTION_DIM, Episode
from .text import encode_instructions
from .tokenizer import ActionTokenizer

#: ImageNet-ish statistics; the vision encoder is trained from scratch here, but
#: keeping the convention means a pretrained ViT can be dropped in unchanged.
IMAGE_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGE_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


@dataclass(frozen=True)
class TransitionIndex:
    episode: int
    step: int
    episode_id: str


class VLATransitionDataset(Dataset):
    """(image, instruction) -> 7 discretised action tokens."""

    def __init__(
        self,
        episodes: Sequence[Episode],
        normalizer: ActionNormalizer,
        action_tokenizer: ActionTokenizer,
        text_tokenizer,
        max_text_tokens: int = 16,
        augment: bool = False,
        augment_seed: int = 0,
    ) -> None:
        if not episodes:
            raise ValueError("dataset needs at least one episode")
        self.episodes = list(episodes)
        self.normalizer = normalizer
        self.action_tokenizer = action_tokenizer
        self.text_tokenizer = text_tokenizer
        self.max_text_tokens = int(max_text_tokens)
        self.augment = bool(augment)
        self._rng = np.random.default_rng(augment_seed)

        self.index: list[TransitionIndex] = [
            TransitionIndex(episode=e, step=t, episode_id=ep.episode_id)
            for e, ep in enumerate(self.episodes)
            for t in range(len(ep))
        ]
        # instructions are per episode, so tokenise once rather than per sample
        self._text_ids = np.asarray(
            encode_instructions(
                text_tokenizer, [ep.instruction for ep in self.episodes], max_text_tokens
            ),
            dtype=np.int64,
        )
        pad_id = getattr(text_tokenizer, "pad_token_id", 0) or 0
        self._text_mask = (self._text_ids != pad_id).astype(np.int64)
        # the gripper is the dimension that decides task success, so keep its
        # class balance visible for diagnostics
        self._actions_norm = [
            self.normalizer.normalize(ep.actions) for ep in self.episodes
        ]

    # ----------------------------------------------------------------- stats
    def __len__(self) -> int:
        return len(self.index)

    @property
    def n_episodes(self) -> int:
        return len(self.episodes)

    def gripper_balance(self) -> float:
        """Fraction of transitions with the gripper closed."""
        closed = sum(float(np.sum(a[:, -1] > 0)) for a in self._actions_norm)
        return closed / max(len(self), 1)

    # ---------------------------------------------------------------- sample
    def _image(self, episode: int, step: int) -> np.ndarray:
        frame = self.episodes[episode].images[step].astype(np.float32) / 255.0
        if self.augment:
            # mild photometric jitter only: geometric augmentation would break
            # the correspondence between pixel position and end-effector target
            frame = frame * self._rng.uniform(0.9, 1.1) + self._rng.uniform(-0.03, 0.03)
            frame = np.clip(frame, 0.0, 1.0)
        frame = (frame - IMAGE_MEAN) / IMAGE_STD
        return np.transpose(frame, (2, 0, 1)).astype(np.float32)   # CHW

    def __getitem__(self, i: int) -> dict[str, torch.Tensor]:
        item = self.index[i]
        ep = self.episodes[item.episode]
        action = ep.actions[item.step]
        normalized = self._actions_norm[item.episode][item.step]
        tokens = self.action_tokenizer.encode(normalized)
        return {
            "image": torch.from_numpy(self._image(item.episode, item.step)),
            "text_ids": torch.from_numpy(self._text_ids[item.episode].copy()),
            "text_mask": torch.from_numpy(self._text_mask[item.episode].copy()),
            "action_tokens": torch.from_numpy(np.asarray(tokens, dtype=np.int64)),
            "action": torch.from_numpy(np.asarray(action, dtype=np.float32)),
            "action_normalized": torch.from_numpy(
                np.asarray(normalized, dtype=np.float32)
            ),
            "episode": torch.tensor(item.episode, dtype=torch.long),
            "step": torch.tensor(item.step, dtype=torch.long),
        }


def collate(batch: Sequence[dict[str, torch.Tensor]]) -> dict[str, torch.Tensor]:
    """Plain stacking - text is already padded to a fixed width."""
    return {key: torch.stack([b[key] for b in batch]) for key in batch[0]}


def split_episodes(
    episodes: Sequence[Episode],
    val_fraction: float = 0.1,
    seed: int = 0,
) -> tuple[list[Episode], list[Episode]]:
    """Episode-level split with a fixed seed (used when no val files exist)."""
    if not 0.0 <= val_fraction < 1.0:
        raise ValueError("val_fraction must be in [0, 1)")
    order = np.random.default_rng(seed).permutation(len(episodes))
    n_val = int(round(len(episodes) * val_fraction))
    val_idx = set(order[:n_val].tolist())
    train = [ep for i, ep in enumerate(episodes) if i not in val_idx]
    val = [ep for i, ep in enumerate(episodes) if i in val_idx]
    return train, val


def make_dataloader(
    dataset: VLATransitionDataset,
    batch_size: int,
    shuffle: bool,
    seed: int = 0,
    num_workers: int = 0,
    drop_last: bool = False,
) -> DataLoader:
    """DataLoader with a seeded generator, so a run is reproducible."""
    generator = torch.Generator()
    generator.manual_seed(int(seed))
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        collate_fn=collate,
        num_workers=num_workers,
        drop_last=drop_last,
        generator=generator if shuffle else None,
    )


def preprocess_observation(
    image: np.ndarray,
    instruction: str,
    text_tokenizer,
    max_text_tokens: int,
    device: torch.device | None = None,
) -> dict[str, torch.Tensor]:
    """Turn a live environment observation into a single-item model batch.

    Shared by closed-loop evaluation so that inference preprocessing cannot
    drift away from training preprocessing.
    """
    frame = np.asarray(image, dtype=np.float32) / 255.0
    frame = (frame - IMAGE_MEAN) / IMAGE_STD
    chw = torch.from_numpy(np.transpose(frame, (2, 0, 1)).astype(np.float32))[None]
    ids = np.asarray(
        encode_instructions(text_tokenizer, [instruction], max_text_tokens),
        dtype=np.int64,
    )
    pad_id = getattr(text_tokenizer, "pad_token_id", 0) or 0
    batch = {
        "image": chw,
        "text_ids": torch.from_numpy(ids),
        "text_mask": torch.from_numpy((ids != pad_id).astype(np.int64)),
    }
    if device is not None:
        batch = {k: v.to(device) for k, v in batch.items()}
    return batch


