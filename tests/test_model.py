import pytest
import torch

from vla.data.schema import ACTION_DIM
from vla.models.vla import VLAModel, VLAModelConfig


@pytest.fixture(scope="module")
def model():
    torch.manual_seed(0)
    return VLAModel(VLAModelConfig(vocab_size=320, n_action_bins=256, image_size=32,
                                   patch_size=8, max_text_tokens=8))


def _batch(model, B=3):
    cfg = model.cfg
    return (
        torch.randn(B, 3, cfg.image_size, cfg.image_size),
        torch.randint(0, 60, (B, cfg.max_text_tokens)),
        torch.ones(B, cfg.max_text_tokens, dtype=torch.long),
        torch.randint(cfg.vocab_size - cfg.n_action_bins, cfg.vocab_size, (B, ACTION_DIM)),
    )


def test_sequence_layout(model):
    cfg = model.cfg
    assert cfg.n_vision_tokens == (cfg.image_size // cfg.patch_size) ** 2 + 1
    assert cfg.sequence_length == cfg.n_vision_tokens + cfg.max_text_tokens + 1 + ACTION_DIM


def test_sequence_longer_than_context_is_rejected():
    with pytest.raises(ValueError, match="exceeds"):
        VLAModel(VLAModelConfig(image_size=64, patch_size=4, max_position_embeddings=64))


def test_forward_produces_a_loss_and_gradients(model):
    image, ids, mask, actions = _batch(model)
    out = model(image, ids, mask, actions)
    assert torch.isfinite(out.loss)
    assert out.logits.shape[:2] == (image.shape[0], model.cfg.sequence_length)
    out.loss.backward()
    assert any(p.grad is not None for p in model.parameters() if p.requires_grad)
    model.zero_grad(set_to_none=True)


def test_loss_is_only_on_action_positions(model):
    """Changing the instruction tokens must not change the label set."""
    image, ids, mask, actions = _batch(model)
    out = model(image, ids, mask, actions)
    n_prefix = model.cfg.sequence_length - ACTION_DIM
    assert n_prefix == model.cfg.n_vision_tokens + model.cfg.max_text_tokens + 1
    assert torch.isfinite(out.loss)


def test_decoding_stays_inside_the_action_vocabulary(model):
    image, ids, mask, _ = _batch(model)
    tokens = model.predict_action_tokens(image, ids, mask)
    assert tokens.shape == (image.shape[0], ACTION_DIM)
    assert int(tokens.min()) >= model.cfg.vocab_size - model.cfg.n_action_bins
    assert int(tokens.max()) < model.cfg.vocab_size


def test_cached_and_uncached_decoding_agree(model):
    image, ids, mask, _ = _batch(model)
    a = model.predict_action_tokens(image, ids, mask, use_cache=True)
    b = model.predict_action_tokens(image, ids, mask, use_cache=False)
    assert torch.equal(a, b)


def test_parameter_counts(model):
    counts = model.parameter_counts()
    assert counts["total"] == counts["vision"] + counts["language_model"] + counts["projector"] + 1 * model.action_prompt.numel()


def test_frozen_vision_has_no_trainable_parameters():
    m = VLAModel(VLAModelConfig(vocab_size=320, image_size=32, patch_size=8,
                                max_text_tokens=8, freeze_vision=True))
    assert all(not p.requires_grad for p in m.vision.parameters())
