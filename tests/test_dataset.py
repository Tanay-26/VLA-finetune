import numpy as np
import torch

from vla.data.dataset import (
    VLATransitionDataset,
    collate,
    make_dataloader,
    preprocess_observation,
    split_episodes,
)


def _dataset(episodes, normalizer, action_tokenizer, text_tokenizer, **kw):
    return VLATransitionDataset(
        episodes, normalizer, action_tokenizer, text_tokenizer, max_text_tokens=16, **kw
    )


def test_flattens_episodes_into_transitions(
    episodes, normalizer, action_tokenizer, text_tokenizer
):
    ds = _dataset(episodes, normalizer, action_tokenizer, text_tokenizer)
    assert len(ds) == sum(len(e) for e in episodes)
    assert ds.n_episodes == len(episodes)


def test_sample_shapes_and_token_range(
    episodes, normalizer, action_tokenizer, text_tokenizer
):
    ds = _dataset(episodes, normalizer, action_tokenizer, text_tokenizer)
    item = ds[0]
    assert item["image"].shape == (3, 32, 32)
    assert item["text_ids"].shape == (16,)
    assert item["action_tokens"].shape == (7,)
    tokens = item["action_tokens"].numpy()
    assert tokens.min() >= action_tokenizer.first_token_id
    assert tokens.max() < action_tokenizer.vocab_size


def test_action_tokens_match_the_stored_action(
    episodes, normalizer, action_tokenizer, text_tokenizer
):
    ds = _dataset(episodes, normalizer, action_tokenizer, text_tokenizer)
    item = ds[5]
    expected = action_tokenizer.encode(normalizer.normalize(item["action"].numpy()))
    assert np.array_equal(item["action_tokens"].numpy(), expected)


def test_collate_stacks(episodes, normalizer, action_tokenizer, text_tokenizer):
    ds = _dataset(episodes, normalizer, action_tokenizer, text_tokenizer)
    batch = collate([ds[i] for i in range(4)])
    assert batch["image"].shape[0] == 4
    assert batch["action_tokens"].shape == (4, 7)


def test_dataloader_is_seeded(episodes, normalizer, action_tokenizer, text_tokenizer):
    ds = _dataset(episodes, normalizer, action_tokenizer, text_tokenizer)
    first = next(iter(make_dataloader(ds, 8, shuffle=True, seed=3)))
    again = next(iter(make_dataloader(ds, 8, shuffle=True, seed=3)))
    other = next(iter(make_dataloader(ds, 8, shuffle=True, seed=4)))
    assert torch.equal(first["step"], again["step"])
    assert not torch.equal(first["step"], other["step"])


def test_augmentation_only_changes_pixels(
    episodes, normalizer, action_tokenizer, text_tokenizer
):
    plain = _dataset(episodes, normalizer, action_tokenizer, text_tokenizer)
    noisy = _dataset(episodes, normalizer, action_tokenizer, text_tokenizer, augment=True)
    assert not torch.equal(plain[0]["image"], noisy[0]["image"])
    assert torch.equal(plain[0]["action_tokens"], noisy[0]["action_tokens"])


def test_split_is_by_episode(episodes):
    train, val = split_episodes(episodes, val_fraction=0.34, seed=0)
    assert len(train) + len(val) == len(episodes)
    assert not ({e.episode_id for e in train} & {e.episode_id for e in val})


def test_inference_preprocessing_matches_training(
    episodes, normalizer, action_tokenizer, text_tokenizer
):
    """Training and closed-loop inference must agree, or the policy sees a
    different distribution at test time than it was trained on."""
    ds = _dataset(episodes, normalizer, action_tokenizer, text_tokenizer)
    ep = episodes[0]
    batch = preprocess_observation(ep.images[0], ep.instruction, text_tokenizer, 16)
    assert torch.allclose(batch["image"][0], ds[0]["image"], atol=1e-6)
    assert torch.equal(batch["text_ids"][0], ds[0]["text_ids"])
