import numpy as np
import pytest

from vla.data.schema import (
    ACTION_DIM,
    ACTION_DIMENSIONS,
    Episode,
    EpisodeValidationError,
    describe,
    validate_episode,
)


def _episode(T=5, action_dim=ACTION_DIM, dtype=np.uint8):
    return Episode(
        episode_id="e0",
        instruction="pick up the red block",
        actions=np.zeros((T, action_dim), dtype=np.float32),
        states=np.zeros((T, 3), dtype=np.float32),
        images=np.zeros((T, 8, 8, 3), dtype=dtype),
    )


def test_dimension_names_are_canonical():
    assert ACTION_DIMENSIONS[-1] == "gripper"
    assert len(ACTION_DIMENSIONS) == ACTION_DIM == 7


def test_valid_episode_passes():
    ep = validate_episode(_episode())
    assert len(ep) == 5 and ep.image_shape == (8, 8, 3)


@pytest.mark.parametrize(
    "mutate, message",
    [
        (lambda e: setattr(e, "actions", np.zeros((5, 3), np.float32)), "actions must be"),
        (lambda e: setattr(e, "actions", np.zeros((0, 7), np.float32)), "empty episode"),
        (lambda e: setattr(e, "states", np.zeros((3, 3), np.float32)), "states must be"),
        (lambda e: setattr(e, "images", np.zeros((5, 8, 8, 3), np.float64)), "uint8"),
        (lambda e: setattr(e, "instruction", "  "), "empty language instruction"),
    ],
)
def test_invalid_episodes_are_rejected(mutate, message):
    ep = _episode()
    mutate(ep)
    with pytest.raises(EpisodeValidationError, match=message):
        validate_episode(ep)


def test_nan_actions_rejected():
    ep = _episode()
    ep.actions[2, 0] = np.nan
    with pytest.raises(EpisodeValidationError, match="NaN"):
        validate_episode(ep)


def test_slice_keeps_schema():
    ep = validate_episode(_episode(T=9))
    part = ep.slice(2, 5)
    assert len(part) == 3
    validate_episode(part)


def test_describe_handles_variable_lengths(episodes):
    stats = describe(episodes).to_dict()
    assert stats["n_episodes"] == len(episodes)
    assert stats["length"]["min"] <= stats["length"]["mean"] <= stats["length"]["max"]
    assert set(stats["action_stats"]) == set(ACTION_DIMENSIONS)
