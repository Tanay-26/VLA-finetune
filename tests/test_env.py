import numpy as np
import pytest

from vla.envs.pickplace import (
    OBJECT_COLORS,
    PickPlaceEnv,
    ScriptedExpert,
    all_instructions,
    rollout_expert,
)


def test_seeded_tasks_are_reproducible():
    a = PickPlaceEnv().sample_task(42)
    b = PickPlaceEnv().sample_task(42)
    c = PickPlaceEnv().sample_task(43)
    assert a.instruction == b.instruction and np.allclose(a.object_pos, b.object_pos)
    assert not (a.instruction == c.instruction and np.allclose(a.object_pos, c.object_pos))


def test_colour_restriction_limits_the_distribution():
    env = PickPlaceEnv(object_colors=["blue"], target_colors=["black"])
    for seed in range(10):
        task = env.sample_task(seed)
        assert task.object_color == "blue" and task.target_color == "black"


def test_unknown_colour_rejected():
    with pytest.raises(ValueError, match="unknown colour"):
        PickPlaceEnv(object_colors=["mauve"])


def test_expert_solves_the_task():
    env = PickPlaceEnv()
    successes = [rollout_expert(env, seed)[3] for seed in range(20)]
    assert np.mean(successes) >= 0.95


def test_episodes_have_different_lengths():
    env = PickPlaceEnv()
    lengths = {len(rollout_expert(env, seed)[2]) for seed in range(20)}
    assert len(lengths) > 3


def test_rollout_is_deterministic():
    env = PickPlaceEnv()
    a = rollout_expert(env, 5)[2]
    b = rollout_expert(env, 5)[2]
    assert np.allclose(np.asarray(a), np.asarray(b))


def test_render_shape_and_dtype():
    env = PickPlaceEnv(image_size=48)
    env.reset(seed=1)
    frame = env.render()
    assert frame.shape == (48, 48, 3) and frame.dtype == np.uint8
    assert frame.std() > 0


def test_image_changes_with_gripper_state():
    env = PickPlaceEnv()
    env.reset(seed=2)
    open_frame = env.render()
    env.step(np.array([0, 0, 0, 0, 0, 0, 1.0], dtype=np.float32))
    assert not np.array_equal(open_frame, env.render())


def test_no_success_without_a_grasp():
    env = PickPlaceEnv()
    env.reset(seed=3)
    for _ in range(10):
        env.step(np.zeros(7, dtype=np.float32))
    assert not env.success()


def test_action_validation():
    env = PickPlaceEnv()
    env.reset(seed=0)
    with pytest.raises(ValueError, match="7 entries"):
        env.step(np.zeros(3))
    with pytest.raises(ValueError, match="NaN"):
        env.step(np.full(7, np.nan))


def test_truncation_after_max_steps():
    env = PickPlaceEnv(max_steps=5)
    env.reset(seed=0)
    results = [env.step(np.zeros(7, dtype=np.float32)) for _ in range(5)]
    assert results[-1].truncated and not results[-1].terminated


def test_all_instructions_cover_the_colours():
    text = " ".join(all_instructions())
    assert all(colour in text for colour in OBJECT_COLORS)


def test_expert_actions_are_executable():
    env = PickPlaceEnv()
    env.reset(seed=7)
    expert = ScriptedExpert(seed=7)
    action = expert.act(env)
    assert np.all(np.abs(action[:3]) <= env.max_translation + 1e-6)
    assert np.all(np.abs(action[3:6]) <= env.max_rotation + 1e-6)
