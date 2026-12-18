"""Training behaviour, on a deliberately tiny problem so the suite stays fast."""
import numpy as np
import pytest
import torch

from vla.config import RunConfig
from vla.data.dataset import VLATransitionDataset
from vla.train import (
    Trainer,
    build_model,
    cosine_schedule,
    list_checkpoints,
    load_base_weights,
    load_checkpoint,
)


def _cfg(tmp_path, **overrides):
    cfg = RunConfig.from_dict(
        {
            "name": "unit",
            "out_dir": str(tmp_path),
            "data": {"image_size": 32, "max_text_tokens": 8},
            "model": {"image_size": 32, "patch_size": 8, "vision_layers": 2,
                      "lm_layers": 2, "lm_hidden": 128, "vision_hidden": 96,
                      "vision_heads": 3, "lm_heads": 4, "max_position_embeddings": 64},
            "train": {"max_steps": 6, "batch_size": 8, "eval_every": 3,
                      "checkpoint_every": 3, "log_every": 100, "device": "cpu"},
            "wandb": {"enabled": False},
        }
    )
    return cfg.with_overrides(overrides) if overrides else cfg


@pytest.fixture
def pieces(tmp_path, episodes, normalizer, action_tokenizer, text_tokenizer):
    cfg = _cfg(tmp_path)
    ds = VLATransitionDataset(
        episodes, normalizer, action_tokenizer, text_tokenizer, max_text_tokens=8
    )
    model = build_model(cfg, vocab_size=action_tokenizer.vocab_size)
    return cfg, model, ds, normalizer, action_tokenizer


def test_cosine_schedule_warms_up_then_decays():
    assert cosine_schedule(0, 100, 10) < cosine_schedule(9, 100, 10)
    assert cosine_schedule(10, 100, 10) == pytest.approx(1.0, abs=1e-6)
    assert cosine_schedule(99, 100, 10) < 0.3
    assert cosine_schedule(0, 0, 0) == 1.0


def test_training_runs_and_writes_artefacts(pieces):
    cfg, model, ds, normalizer, action_tokenizer = pieces
    trainer = Trainer(cfg, model, ds, ds, normalizer, action_tokenizer,
                      device=torch.device("cpu"), verbose=False)
    history = trainer.fit()
    assert len(history.steps) == 6
    assert history.val_loss, "validation should have run at least once"
    assert (cfg.run_dir / "history.json").exists()
    assert (cfg.run_dir / "parameters.json").exists()
    assert (cfg.run_dir / "config.yaml").exists()
    assert list_checkpoints(cfg.run_dir)


def test_loss_decreases_on_a_tiny_problem(tmp_path, episodes, normalizer,
                                          action_tokenizer, text_tokenizer):
    cfg = _cfg(tmp_path, **{"train.max_steps": 40, "train.lr": 1e-3})
    ds = VLATransitionDataset(
        episodes, normalizer, action_tokenizer, text_tokenizer, max_text_tokens=8
    )
    model = build_model(cfg, vocab_size=action_tokenizer.vocab_size)
    trainer = Trainer(cfg, model, ds, None, normalizer, action_tokenizer,
                      device=torch.device("cpu"), verbose=False)
    history = trainer.fit()
    first = np.mean(history.train_loss[:5])
    last = np.mean(history.train_loss[-5:])
    assert last < first, f"loss did not fall: {first:.3f} -> {last:.3f}"


def test_checkpoint_round_trip(pieces):
    cfg, model, ds, normalizer, action_tokenizer = pieces
    trainer = Trainer(cfg, model, ds, None, normalizer, action_tokenizer,
                      device=torch.device("cpu"), verbose=False)
    trainer.fit()
    path = list_checkpoints(cfg.run_dir)[-1]
    restored = load_checkpoint(path, device=torch.device("cpu"))
    image = torch.randn(2, 3, 32, 32)
    ids = torch.randint(0, 10, (2, 8))
    mask = torch.ones(2, 8, dtype=torch.long)
    trainer.model.eval()
    assert torch.equal(
        restored.predict_action_tokens(image, ids, mask),
        trainer.model.cpu().predict_action_tokens(image, ids, mask),
    )


def test_init_from_rejects_a_lora_checkpoint(tmp_path, pieces):
    cfg, model, ds, normalizer, action_tokenizer = pieces
    lora_cfg = cfg.with_overrides({"lora.regime": "lora", "name": "lora_run"})
    lora_model = build_model(lora_cfg, vocab_size=action_tokenizer.vocab_size)
    trainer = Trainer(lora_cfg, lora_model, ds, None, normalizer, action_tokenizer,
                      device=torch.device("cpu"), verbose=False)
    trainer.fit()
    path = list_checkpoints(lora_cfg.run_dir)[-1]
    fresh = build_model(_cfg(tmp_path), vocab_size=action_tokenizer.vocab_size)
    with pytest.raises(ValueError, match="saved from a LoRA run"):
        load_base_weights(fresh, path)


def test_init_from_missing_file(pieces, tmp_path):
    cfg, model, *_ = pieces
    with pytest.raises(FileNotFoundError):
        load_base_weights(model, tmp_path / "nope.pt")


def test_regime_without_trainable_parameters_is_rejected(tmp_path, pieces):
    cfg, model, ds, normalizer, action_tokenizer = pieces
    for p in model.parameters():
        p.requires_grad_(False)
    with pytest.raises(ValueError, match="no trainable parameters"):
        Trainer(cfg, model, ds, None, normalizer, action_tokenizer,
                device=torch.device("cpu"), verbose=False)
