# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

import numpy as np
import pytest

from url_benchmark import dmc
from url_benchmark import goals
from url_benchmark.in_memory_replay_buffer import ReplayBuffer
from url_benchmark.custom_dmc_tasks import wind as _wind
from url_benchmark.custom_dmc_tasks.wind import WindConfig, WindContext, ContextSampler, quadrant_of


def _make(task: str = "antwind_stand", seed: int = 12, **wind_kwargs) -> dmc.EnvWrapper:
    return dmc.make(task, obs_type="states", frame_stack=1, action_repeat=1, seed=seed,
                    wind=WindConfig(**wind_kwargs))


# # # sampler # # #

@pytest.mark.parametrize("angle,expected", [(0, 0), (89.999, 0), (90, 1), (180, 2), (269.9, 2), (270, 3),
                                            (359.9, 3), (360, 0), (-1, 3), (450, 1)])
def test_quadrant_of(angle: float, expected: int) -> None:
    assert quadrant_of(angle) == expected


@pytest.mark.parametrize("heldout", range(4))
def test_quadrant_split_disjoint(heldout: int) -> None:
    split = f"quadrant_holdout_{heldout}"
    train = ContextSampler(WindConfig(split=split, phase="train"), seed=0)
    test = ContextSampler(WindConfig(split=split, phase="test"), seed=0)
    lo, hi = _wind.DEFAULT_MAGNITUDE_RANGE
    train_quadrants = set()
    for _ in range(10000):
        ctx = train.sample()
        q = quadrant_of(ctx.angle_deg)
        assert q != heldout
        train_quadrants.add(q)
        assert lo <= ctx.magnitude <= hi
        assert train.contains(ctx, "train") and not train.contains(ctx, "test")
        ctx = test.sample()
        assert quadrant_of(ctx.angle_deg) == heldout
        assert test.contains(ctx, "test") and not test.contains(ctx, "train")
    assert train_quadrants == set(range(4)) - {heldout}


@pytest.mark.parametrize("split", sorted(_wind.WIND_SPLITS))
def test_all_splits_sample(split: str) -> None:
    for phase in ("train", "test", "all"):
        sampler = ContextSampler(WindConfig(split=split, phase=phase), seed=1)
        for _ in range(100):
            ctx = sampler.sample()
            assert sampler.contains(ctx, phase)
            assert 0 <= ctx.angle_deg < 360


def test_sampler_determinism_and_offset() -> None:
    def seq(seed: int, offset: int = 0) -> list:
        sampler = ContextSampler(WindConfig(seed_offset=offset), seed=seed)
        return [sampler.sample() for _ in range(20)]
    assert seq(3) == seq(3)
    assert seq(3) != seq(4)
    assert seq(3) != seq(3, offset=1)


def test_fixed_mode_and_context_array() -> None:
    sampler = ContextSampler(WindConfig(mode="fixed", angle_deg=90, magnitude=0.3), seed=0)
    ctx = sampler.sample()
    assert ctx == WindContext(90.0, 0.3)
    np.testing.assert_allclose(ctx.as_array(), [0, 0.3, 0.3], atol=1e-6)
    assert ctx.as_array().dtype == np.float32
    assert ctx.as_array().shape == (_wind.CONTEXT_DIM,)


# # # environment # # #

def test_specs_and_time_step() -> None:
    env = _make()
    assert env.observation_spec().shape == (27,)
    assert env.action_spec().shape == (8,)
    assert env.context_dim == 3
    ts = env.reset()
    assert isinstance(ts, dmc.ExtendedContextTimeStep)
    assert ts.observation.shape == (27,)
    assert ts.context.shape == (3,) and ts.context.dtype == np.float32
    assert ts.physics.size > 0
    env = _make(observe_wind=True)
    assert env.observation_spec().shape == (29,)
    ts = env.reset()
    assert ts.observation.shape == (29,)
    np.testing.assert_allclose(ts.observation[-2:], ts.context[:2], atol=1e-6)


def test_goal_context_time_step() -> None:
    env = dmc.make("antwind_stand", seed=12, goal_space="ant_pos_vel")
    ts = env.reset()
    assert isinstance(ts, dmc.ExtendedGoalContextTimeStep)
    assert ts.goal.shape == (6,)
    assert ts.context.shape == (3,)
    ts = env.step(np.zeros(8, dtype=np.float32))
    assert isinstance(ts, dmc.ExtendedGoalContextTimeStep)


def test_fixed_yaw_initialization() -> None:
    env = _make()
    for _ in range(5):
        env.reset()
        assert abs(env.physics.yaw()) <= 0.1 + 1e-6
        assert env.physics.torso_upright() > 0.99


def test_wind_force_applied() -> None:
    env = _make(mode="fixed", angle_deg=90, magnitude=0.3)
    env.reset()
    physics = env.physics
    expected = 0.3 * physics.weight()
    np.testing.assert_allclose(physics.named.data.xfrc_applied['torso'], [0, expected, 0, 0, 0, 0], atol=1e-9)
    env.step(np.zeros(8, dtype=np.float32))
    np.testing.assert_allclose(physics.named.data.xfrc_applied['torso'], [0, expected, 0, 0, 0, 0], atol=1e-9)
    env = _make(mode="fixed", angle_deg=90, magnitude=0.0)
    env.reset()
    env.step(np.zeros(8, dtype=np.float32))
    assert not np.any(env.physics.named.data.xfrc_applied)


def test_zero_wind_matches_no_wind() -> None:
    rng = np.random.RandomState(0)
    actions = rng.uniform(-1, 1, size=(100, 8)).astype(np.float32)
    states = []
    for cfg in [WindConfig(split="none"), WindConfig(mode="fixed", angle_deg=37.0, magnitude=0.0)]:
        env = dmc.make("antwind_stand", seed=5, wind=cfg)
        env.reset()
        for a in actions:
            env.step(a)
        states.append(env.physics.get_state().copy())
    np.testing.assert_allclose(states[0], states[1], atol=1e-8)


@pytest.mark.parametrize("angle", [0, 135, 270])
def test_drift_aligns_with_wind(angle: float) -> None:
    env = _make(seed=3, mode="fixed", angle_deg=angle, magnitude=0.25)
    rng = np.random.RandomState(0)
    direction = WindContext(angle, 1.0).direction
    disps = []
    for _ in range(3):
        env.reset()
        start = env.physics.xy().copy()
        for _ in range(200):
            env.step(rng.uniform(-0.5, 0.5, size=8).astype(np.float32))
        disps.append(env.physics.xy() - start)
    mean = np.mean(disps, axis=0)
    cos = float(mean @ direction / np.linalg.norm(mean))
    assert cos > 0.5, f"Drift {mean} not aligned with wind {direction}"


def test_context_per_episode_and_set_context() -> None:
    env = _make(seed=4)
    contexts = []
    for _ in range(3):
        ts = env.reset()
        ctx = ts.context.copy()
        for _ in range(5):
            ts = env.step(np.zeros(8, dtype=np.float32))
            np.testing.assert_array_equal(ts.context, ctx)
        contexts.append(ctx)
    assert not np.allclose(contexts[0], contexts[1])
    forced = WindContext(300.0, 0.2)
    env.set_context(forced)
    for _ in range(2):
        ts = env.reset()
        np.testing.assert_allclose(ts.context, forced.as_array())
        assert env.current_context == forced
    env.set_context(None)
    ts = env.reset()
    assert not np.allclose(ts.context, forced.as_array())


def test_replay_buffer_stores_context() -> None:
    env = _make()
    rb = ReplayBuffer(12, 0.9, True)
    ts = env.reset()
    rb.add(ts, {})
    assert "context" in rb._current_episode
    assert "physics" in rb._current_episode


def test_extract_physics() -> None:
    env = _make()
    env.reset()
    phy = dmc.extract_physics(env)
    assert {"torso_height", "torso_upright", "torso_velocity#0"} <= set(phy)


# # # rewards & goals # # #

def test_goal_space_dim() -> None:
    assert goals.get_goal_space_dim("ant_pos_vel") == 6


@pytest.mark.parametrize("task", ["stand", "stay", "walk", "run", "run0", "run90", "run225", "vel1_0", "vel-0.5_1",
                                  "goto5_0", "goto0_-5"])
def test_rewards_in_range(task: str) -> None:
    env = _make(f"antwind_{task}")
    env.reset()
    for _ in range(3):
        ts = env.step(np.random.uniform(-1, 1, size=8).astype(np.float32))
        assert 0 <= ts.reward <= 1


def test_unknown_task() -> None:
    with pytest.raises(ValueError):
        _make("antwind_fly")


def test_run90_reward_positive_for_y_motion() -> None:
    reward = goals.get_reward_function("antwind_run90")
    physics = reward._env.physics
    with physics.reset_context():
        physics.named.data.qpos['root'][:7] = [0, 0, 0.55, 1, 0, 0, 0]
        physics.named.data.qvel['root'][:3] = [0, 2.0, 0]
    state_y = physics.get_state().copy()
    with physics.reset_context():
        physics.named.data.qvel['root'][:3] = [0, -2.0, 0]
    state_neg = physics.get_state().copy()
    with physics.reset_context():
        physics.named.data.qvel['root'][:3] = [2.0, 0, 0]
    state_x = physics.get_state().copy()
    assert reward.from_physics(state_y) > 0.5
    assert reward.from_physics(state_neg) == 0
    assert reward.from_physics(state_x) == pytest.approx(0, abs=1e-6)
