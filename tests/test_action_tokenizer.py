import numpy as np
import pytest

from vla.data.tokenizer import ActionTokenizer


def test_tokens_live_at_the_end_of_the_vocabulary():
    t = ActionTokenizer(n_bins=256, vocab_size=1000)
    assert t.first_token_id == 744
    assert t.action_token_ids[0] == 744 and t.action_token_ids[-1] == 999


def test_round_trip_error_is_bounded(rng):
    t = ActionTokenizer(n_bins=256, vocab_size=512)
    z = rng.uniform(-1, 1, size=(200, 7)).astype(np.float32)
    assert t.round_trip_error(z) <= t.max_quantization_error + 1e-7


def test_fewer_bins_means_more_error(rng):
    z = rng.uniform(-1, 1, size=(200, 7)).astype(np.float32)
    coarse = ActionTokenizer(n_bins=32, vocab_size=512)
    fine = ActionTokenizer(n_bins=256, vocab_size=512)
    assert coarse.round_trip_error(z) > fine.round_trip_error(z)


def test_encode_decode_identity_on_bin_centres():
    t = ActionTokenizer(n_bins=8, vocab_size=64)
    centres = np.linspace(-1, 1, 8, dtype=np.float32)
    z = np.tile(centres[:7], (3, 1))
    assert np.allclose(t.decode(t.encode(z)), z, atol=1e-6)


def test_out_of_range_ids_are_clamped():
    t = ActionTokenizer(n_bins=16, vocab_size=64)
    decoded = t.decode(np.array([[0, 5, 63, 64, 100, 48, 48]]))
    assert decoded.min() >= -1.0 and decoded.max() <= 1.0


def test_is_action_token():
    t = ActionTokenizer(n_bins=16, vocab_size=64)
    flags = t.is_action_token(np.array([0, 47, 48, 63, 64]))
    assert list(flags) == [False, False, True, True, False]


def test_wrong_action_width_rejected():
    t = ActionTokenizer(n_bins=16, vocab_size=64)
    with pytest.raises(ValueError, match="last dimension"):
        t.encode(np.zeros((2, 5), dtype=np.float32))


@pytest.mark.parametrize("bins,vocab", [(1, 64), (256, 256), (256, 10)])
def test_invalid_configurations(bins, vocab):
    with pytest.raises(ValueError):
        ActionTokenizer(n_bins=bins, vocab_size=vocab)
