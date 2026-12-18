import pytest

from vla.models.lora import (
    DEFAULT_TARGETS,
    LoRASettings,
    apply_lora,
    parameter_report,
    resolve_targets,
    save_adapter,
)
from vla.models.vla import VLAModel, VLAModelConfig


def _model():
    return VLAModel(VLAModelConfig(vocab_size=320, image_size=32, patch_size=8,
                                   max_text_tokens=8))


def test_lora_trains_far_fewer_parameters_than_full():
    full = parameter_report(apply_lora(_model(), LoRASettings(regime="full")))
    lora = parameter_report(apply_lora(_model(), LoRASettings(regime="lora", rank=8)))
    assert lora["trainable_parameters"] < full["trainable_parameters"] / 10
    assert lora["trainable_fraction"] < 0.1


def test_rank_increases_the_adapter_size():
    small = parameter_report(apply_lora(_model(), LoRASettings(regime="lora", rank=4)))
    large = parameter_report(apply_lora(_model(), LoRASettings(regime="lora", rank=16)))
    assert large["trainable_parameters"] > small["trainable_parameters"]


def test_mlp_targets_add_parameters():
    attn = parameter_report(
        apply_lora(_model(), LoRASettings(regime="lora", rank=8, target_modules=("c_attn",)))
    )
    both = parameter_report(
        apply_lora(
            _model(),
            LoRASettings(regime="lora", rank=8, target_modules=DEFAULT_TARGETS["gpt2_mlp"]),
        )
    )
    assert both["trainable_parameters"] > attn["trainable_parameters"]


def test_frozen_regime_freezes_the_decoder_but_not_the_projector():
    model = apply_lora(_model(), LoRASettings(regime="frozen"))
    decoder_blocks = [
        p for n, p in model.language_model.named_parameters() if n.startswith("transformer.h")
    ]
    assert all(not p.requires_grad for p in decoder_blocks)
    assert all(p.requires_grad for p in model.projector.parameters())


def test_head_regime_is_the_smallest():
    head = parameter_report(apply_lora(_model(), LoRASettings(regime="head")))
    frozen = parameter_report(apply_lora(_model(), LoRASettings(regime="frozen")))
    assert head["trainable_parameters"] < frozen["trainable_parameters"]


def test_unknown_regime():
    with pytest.raises(ValueError, match="unknown regime"):
        apply_lora(_model(), LoRASettings(regime="prefix-tuning"))


def test_invalid_lora_settings():
    with pytest.raises(ValueError, match="rank"):
        LoRASettings(regime="lora", rank=0).validate()
    with pytest.raises(ValueError, match="target module"):
        LoRASettings(regime="lora", target_modules=()).validate()


def test_missing_targets_are_reported():
    model = _model()
    with pytest.raises(ValueError, match="none of the requested LoRA targets"):
        resolve_targets(model.language_model, ["q_proj"])


def test_adapter_round_trip(tmp_path):
    model = apply_lora(_model(), LoRASettings(regime="lora", rank=4))
    path = save_adapter(model, tmp_path / "adapter")
    assert path is not None and (tmp_path / "adapter").exists()
    assert save_adapter(apply_lora(_model(), LoRASettings(regime="full")), tmp_path / "x") is None


def test_label_describes_the_arm():
    assert "r8" in LoRASettings(regime="lora", rank=8).label
    assert LoRASettings(regime="full").label == "full"
