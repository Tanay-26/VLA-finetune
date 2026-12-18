import numpy as np
import pytest

from vla.data.normalizer import ActionNormalizer, NormalizationStats
from vla.data.schema import GRIPPER_INDEX


def test_round_trip_is_lossless_inside_the_band(normalizer, episodes):
    actions = episodes[0].actions
    back = normalizer.denormalize(normalizer.normalize(actions))
    # values inside [q01, q99] come back exactly; the gripper is a sign
    inside = (actions >= normalizer.stats.low) & (actions <= normalizer.stats.high)
    assert np.allclose(back[inside], actions[inside], atol=1e-5)


def test_normalized_range(normalizer, episodes):
    z = normalizer.normalize(np.concatenate([e.actions for e in episodes]))
    assert z.min() >= -1.0 and z.max() <= 1.0


def test_gripper_is_passthrough(normalizer):
    raw = np.zeros((2, 7), dtype=np.float32)
    raw[0, GRIPPER_INDEX] = 1.0
    raw[1, GRIPPER_INDEX] = -1.0
    z = normalizer.normalize(raw)
    assert z[0, GRIPPER_INDEX] == 1.0 and z[1, GRIPPER_INDEX] == -1.0
    assert normalizer.denormalize(z)[0, GRIPPER_INDEX] == 1.0


def test_degenerate_dimension_does_not_blow_up(episodes):
    """Roll and pitch are constant in this planar task - that must not divide by zero."""
    nm = ActionNormalizer.fit(episodes)
    z = nm.normalize(np.concatenate([e.actions for e in episodes]))
    assert np.isfinite(z).all()
    assert np.allclose(z[:, 3], 0.0) and np.allclose(z[:, 4], 0.0)


def test_percentiles_resist_an_outlier(episodes):
    nm = ActionNormalizer.fit(episodes, percentile=1.0)
    spiked = [e for e in episodes]
    spiked[0].actions[0, 0] = 50.0
    nm_spiked = ActionNormalizer.fit(spiked, percentile=1.0)
    assert nm_spiked.stats.high[0] < 1.0, "a single outlier must not set the scale"
    spiked[0].actions[0, 0] = nm.stats.mean[0]       # restore the shared fixture


def test_save_and_load(normalizer, tmp_path):
    path = normalizer.save(tmp_path / "norm.json")
    again = ActionNormalizer.load(path)
    assert np.allclose(again.stats.low, normalizer.stats.low)
    assert again.stats.passthrough == normalizer.stats.passthrough


def test_stats_round_trip(normalizer):
    assert np.allclose(
        NormalizationStats.from_dict(normalizer.stats.to_dict()).high,
        normalizer.stats.high,
    )


def test_fit_requires_data():
    with pytest.raises(ValueError):
        ActionNormalizer.fit([])
