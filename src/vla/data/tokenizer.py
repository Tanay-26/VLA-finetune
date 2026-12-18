"""OpenVLA-style action tokenisation.

OpenVLA does not regress continuous actions.  It discretises each normalised
action dimension into 256 uniform bins and *overwrites the least-used 256 tokens
of the language model's vocabulary* with those bins, so predicting an action is
exactly next-token prediction and the pretrained LM head can be reused as is.

This module implements that mapping:

    normalised action in [-1, 1]  ->  bin index in [0, 255]  ->  token id

The quantisation error is bounded by half a bin width, i.e. ``1/256`` in
normalised units - about 0.4 % of the action range.  :meth:`round_trip_error`
measures it, and a test asserts the bound.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .schema import ACTION_DIM


@dataclass
class ActionTokenizer:
    """Uniform discretisation of normalised actions onto reserved token ids.

    Parameters
    ----------
    n_bins:
        number of discretisation levels per dimension (OpenVLA uses 256).
    vocab_size:
        size of the language model's vocabulary; the action tokens occupy the
        last ``n_bins`` ids, which is OpenVLA's "overwrite the rarest tokens"
        trick.
    """

    n_bins: int = 256
    vocab_size: int = 2048

    def __post_init__(self) -> None:
        if self.n_bins < 2:
            raise ValueError("n_bins must be at least 2")
        if self.vocab_size <= self.n_bins:
            raise ValueError(
                f"vocab_size ({self.vocab_size}) must exceed n_bins ({self.n_bins})"
            )
        # bin centres in [-1, 1]
        self._centres = np.linspace(-1.0, 1.0, self.n_bins, dtype=np.float32)
        self._width = float(self._centres[1] - self._centres[0])

    # ------------------------------------------------------------------ ids
    @property
    def first_token_id(self) -> int:
        """Lowest vocabulary id reserved for actions."""
        return self.vocab_size - self.n_bins

    @property
    def action_token_ids(self) -> np.ndarray:
        return np.arange(self.first_token_id, self.vocab_size, dtype=np.int64)

    def is_action_token(self, token_ids: np.ndarray) -> np.ndarray:
        t = np.asarray(token_ids)
        return (t >= self.first_token_id) & (t < self.vocab_size)

    # ------------------------------------------------------------- encoding
    def bins(self, normalized: np.ndarray) -> np.ndarray:
        """Normalised action -> bin index, nearest centre."""
        z = np.clip(np.asarray(normalized, dtype=np.float32), -1.0, 1.0)
        idx = np.rint((z + 1.0) / 2.0 * (self.n_bins - 1))
        return idx.astype(np.int64)

    def encode(self, normalized: np.ndarray) -> np.ndarray:
        """Normalised action (..., 7) -> token ids (..., 7)."""
        z = np.asarray(normalized)
        if z.shape[-1] != ACTION_DIM:
            raise ValueError(f"expected last dimension {ACTION_DIM}, got {z.shape}")
        return self.bins(z) + self.first_token_id

    def decode(self, token_ids: np.ndarray) -> np.ndarray:
        """Token ids (..., 7) -> normalised action (..., 7).

        Ids outside the reserved range are clamped: a half-trained model will
        emit them, and crashing on that would make early-checkpoint evaluation
        impossible.
        """
        t = np.asarray(token_ids, dtype=np.int64)
        idx = np.clip(t - self.first_token_id, 0, self.n_bins - 1)
        return self._centres[idx].astype(np.float32)

    # ----------------------------------------------------------- diagnostics
    def round_trip_error(self, normalized: np.ndarray) -> float:
        """Max absolute error introduced purely by discretisation."""
        z = np.clip(np.asarray(normalized, dtype=np.float32), -1.0, 1.0)
        return float(np.max(np.abs(self.decode(self.encode(z)) - z)))

    @property
    def max_quantization_error(self) -> float:
        return self._width / 2.0

    def describe(self) -> dict[str, object]:
        return {
            "n_bins": self.n_bins,
            "vocab_size": self.vocab_size,
            "first_action_token_id": self.first_token_id,
            "bin_width_normalized": self._width,
            "max_quantization_error": self.max_quantization_error,
            "tokens_per_action": ACTION_DIM,
        }
