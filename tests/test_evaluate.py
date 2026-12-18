"""Evaluation protocol: offline metrics, closed-loop rollouts, fixed seeds."""
import numpy as np
import pytest
import torch

from vla.data.dataset import VLATransitionDataset, make_dataloader
from vla.data.schema import ACTION_DIMENSIONS
from vla.evaluate import (
    best_checkpoint,
    evaluation_seeds,
    expert_reference,
    offline_metrics,
    rollout_policy,
)
from vla.models.vla import VLAModel, VLAModelConfig


@pytest.fixture(scope="module")
def tiny_model(action_tokenizer):
    torch.manual_seed(0)
    return VLAModel(
        VLAModelConfig(
            vocab_size=action_tokenizer.vocab_size,
            image_size=32,
            patch_size=8,
            max_text_tokens=8,
            vision_layers=2,
            lm_layers=2,
            lm_hidden=128,
            vision_hidden=96,
            max_position_embeddings=64,
        )
    )


def test_evaluation_seeds_are_fixed_and_disjoint_from_training():
    seeds = evaluation_seeds(5, offset=10_000)
    assert seeds == [10000, 10001, 10002, 10003, 10004]
    assert seeds == evaluation_seeds(5, offset=10_000)
    assert min(seeds) > 1000, "evaluation seeds must not overlap demonstration seeds"


def test_expert_reference_is_the_ceiling():
    ref = expert_reference(evaluation_seeds(10), image_size=32, max_steps=40)
    assert ref["success_rate"] >= 0.9 and ref["n_episodes"] == 10


def test_offline_metrics_shape_and_bounds(
    tiny_model, episodes, normalizer, action_tokenizer, text_tokenizer
):
    ds = VLATransitionDataset(
        episodes, normalizer, action_tokenizer, text_tokenizer, max_text_tokens=8
    )
    loader = make_dataloader(ds, 16, shuffle=False)
    m = offline_metrics(
        tiny_model, loader, normalizer, action_tokenizer, device=torch.device("cpu")
    )
    assert 0.0 <= m.token_accuracy <= 1.0
    assert 0.0 <= m.exact_match <= m.token_accuracy + 1e-9
    assert set(m.mae_physical) == set(ACTION_DIMENSIONS)
    assert set(m.per_dimension_accuracy) == set(ACTION_DIMENSIONS)
    assert m.n_transitions == len(ds)
    assert np.isfinite(list(m.mae_physical.values())).all()


def test_rollout_runs_and_reports_every_episode(
    tiny_model, normalizer, action_tokenizer, text_tokenizer
):
    seeds = evaluation_seeds(4)
    m = rollout_policy(
        tiny_model, normalizer, action_tokenizer, text_tokenizer, seeds,
        image_size=32, max_steps=12, max_text_tokens=8, device=torch.device("cpu"),
    )
    assert m.n_episodes == 4 == len(m.per_episode)
    assert 0.0 <= m.success_rate <= 1.0
    assert {r["seed"] for r in m.per_episode} == set(seeds)
    assert all(r["steps"] <= 12 for r in m.per_episode)


def test_batching_does_not_change_outcomes(
    tiny_model, normalizer, action_tokenizer, text_tokenizer
):
    """Chunk size is a performance knob; it must not alter any episode result."""
    seeds = evaluation_seeds(4)
    kw = dict(
        image_size=32, max_steps=12, max_text_tokens=8, device=torch.device("cpu")
    )
    one = rollout_policy(tiny_model, normalizer, action_tokenizer, text_tokenizer,
                         seeds, chunk_size=1, **kw)
    many = rollout_policy(tiny_model, normalizer, action_tokenizer, text_tokenizer,
                          seeds, chunk_size=4, **kw)
    assert [r["success"] for r in one.per_episode] == [r["success"] for r in many.per_episode]
    assert [r["steps"] for r in one.per_episode] == [r["steps"] for r in many.per_episode]


def test_rollouts_are_deterministic(
    tiny_model, normalizer, action_tokenizer, text_tokenizer
):
    kw = dict(image_size=32, max_steps=10, max_text_tokens=8, device=torch.device("cpu"))
    a = rollout_policy(tiny_model, normalizer, action_tokenizer, text_tokenizer,
                       evaluation_seeds(3), **kw)
    b = rollout_policy(tiny_model, normalizer, action_tokenizer, text_tokenizer,
                       evaluation_seeds(3), **kw)
    assert a.to_dict() == b.to_dict()


def test_best_checkpoint_picks_the_highest_success():
    from vla.evaluate import CheckpointEvaluation, OfflineMetrics, RolloutMetrics

    def make(step, success, exact):
        return CheckpointEvaluation(
            step=step,
            offline=OfflineMetrics(0.5, exact, 0.5, 0.1, {}, 10),
            rollout=RolloutMetrics(success, 10, 20.0, 0.1, 0.5),
        )

    evals = [make(100, 0.2, 0.3), make(200, 0.6, 0.1), make(300, 0.6, 0.4)]
    assert best_checkpoint(evals).step == 300
    with pytest.raises(ValueError):
        best_checkpoint([])
