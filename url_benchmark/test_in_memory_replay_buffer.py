# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

import pickle
from url_benchmark.dmc import TimeStep
from url_benchmark.in_memory_replay_buffer import ReplayBuffer

from typing import List

import numpy as np
from dm_env import StepType
import pytest

fixed_episode_lengths = [10, 10, 10, 10, 10]
variable_episode_lengths = [2, 3, 5, 6, 7]
@pytest.mark.parametrize('test_data', [(10, fixed_episode_lengths, None, False, 10),
                                       (5, fixed_episode_lengths, None, True, 10),
                                       (10, variable_episode_lengths, 8, False, 5),
                                       (5, variable_episode_lengths, 8, True, 5)])
def test_avg_episode_length_fixed_length_not_full(test_data) -> None:
    max_episodes, episode_lengths, max_episode_length, is_full, avg_episode_length = test_data
    replay_storage = ReplayBuffer(
        max_episodes=max_episodes, discount=1, future=1, max_episode_length=max_episode_length)
    meta = {'z': np.ones((3, 3))}
    for episode_length in episode_lengths:
        for time_step in _create_dummy_episode(episode_length):
            replay_storage.add(time_step, meta=meta)
    assert replay_storage._full == is_full
    assert replay_storage.avg_episode_length == avg_episode_length

@pytest.mark.parametrize('test_data', [(10, 5, 7), (10, 10, 7)])
def test_backward_compatibility(test_data) -> None:
    max_episodes, episodes_count, episode_length  = test_data
    is_full = max_episodes == episodes_count
    replay_storage = ReplayBuffer(max_episodes=max_episodes, discount=1, future=1, max_episode_length=episode_length + 1)    
    meta = {'z': np.ones((3, 3))}
    for _ in range(episodes_count):
        for time_step in _create_dummy_episode(episode_length):
            replay_storage.add(time_step, meta=meta)
    # remove attributes recently added
    del replay_storage._episodes_length
    del replay_storage._episodes_selection_probability
    del replay_storage._is_fixed_episode_length
    del replay_storage._max_episode_length
    
    loaded_replay_storage = pickle.loads(pickle.dumps(replay_storage))
    assert loaded_replay_storage._idx == episodes_count%max_episodes
    assert loaded_replay_storage._full == is_full
    assert (loaded_replay_storage._episodes_length[:episodes_count]==episode_length).all()
    assert (loaded_replay_storage._episodes_length[episodes_count:]==0).all()
    assert loaded_replay_storage._max_episode_length is None
    

def _create_dummy_episode(episode_length: int) -> List[TimeStep]:
    time_steps = []
    for i in range(episode_length+1):
        step_type = StepType.MID
        if i == 0:
            step_type = StepType.FIRST
        elif i == episode_length:
            step_type = StepType.LAST
        time_step = TimeStep(step_type=step_type, observation=np.zeros(
            (3, 3)), reward=1, discount=1)
        time_steps.append(time_step)
    return time_steps


# # # context (eg: wind for antwind) # # #

import dataclasses
import typing as tp
from url_benchmark.dmc import ExtendedTimeStep


@dataclasses.dataclass
class _ContextTimeStep(ExtendedTimeStep):
    context: np.ndarray


def _create_context_episode(episode_length: int, context: np.ndarray, obs_dim: int = 4) -> List[_ContextTimeStep]:
    time_steps = []
    for i in range(episode_length + 1):
        step_type = StepType.MID
        if i == 0:
            step_type = StepType.FIRST
        elif i == episode_length:
            step_type = StepType.LAST
        ts = _ContextTimeStep(step_type=step_type, observation=np.full((obs_dim,), i, dtype=np.float32),
                              reward=float(i), discount=1.0, action=np.full((2,), i, dtype=np.float32),
                              context=np.array(context, dtype=np.float32))
        ts.physics = np.full((3,), i, dtype=np.float32)
        time_steps.append(ts)
    return time_steps


def _fill(buffer: ReplayBuffer, contexts: tp.Sequence[tp.Sequence[float]], episode_length: int = 6) -> None:
    for ctx in contexts:
        for ts in _create_context_episode(episode_length, np.array(ctx)):
            buffer.add(ts, meta={'z': np.ones((5,), dtype=np.float32)})


_CONTEXTS = [[1.0, 0.0, 1.0], [0.0, 2.0, 2.0], [-3.0, 0.0, 3.0], [0.0, -4.0, 4.0]]


@pytest.mark.parametrize("future", [1.0, 0.9])
def test_context_sampling(future: float) -> None:
    buffer = ReplayBuffer(max_episodes=10, discount=0.99, future=future)
    _fill(buffer, _CONTEXTS)
    assert buffer.has_context
    batch = buffer.sample(64)
    assert "context" not in batch.meta, "context should not be provided as meta"
    assert set(batch.meta) == {"z"}
    assert batch.context is not None and batch.context.shape == (64, 3)
    assert batch.next_context is not None and batch.next_context.shape == (64, 3)
    # context is constant per episode: magnitude identifies the episode,
    # and obs value identifies the time step; check alignment with the episode
    mags = batch.context[:, 2]
    assert set(np.unique(mags)).issubset({1.0, 2.0, 3.0, 4.0})
    np.testing.assert_array_equal(batch.context, batch.next_context)
    if future < 1:
        assert batch.future_context is not None
        np.testing.assert_array_equal(batch.context, batch.future_context)
    else:
        assert batch.future_context is None
    # moving to torch keeps context
    tbatch = batch.to("cpu")
    assert tuple(tbatch.context.shape) == (64, 3)


def test_episode_context_and_subset() -> None:
    buffer = ReplayBuffer(max_episodes=10, discount=0.99, future=0.9)
    _fill(buffer, _CONTEXTS)
    ctx = buffer.episode_context()
    np.testing.assert_array_equal(ctx, np.array(_CONTEXTS, dtype=np.float32))
    mask = ctx[:, 2] != 3.0  # drop episode 3
    sub = buffer.subset(mask)
    assert len(sub) == 3 and len(buffer) == 4
    assert sub._full and sub._max_episodes == 3
    np.testing.assert_array_equal(sub.episode_context()[:, 2], [1.0, 2.0, 4.0])
    for _ in range(5):
        batch = sub.sample(128)
        assert 3.0 not in set(batch.context[:, 2].tolist())
    # sub buffer is a copy
    sub._storage["context"][:] = 0
    assert buffer.episode_context()[:, 2].tolist() == [1.0, 2.0, 3.0, 4.0]
    # survives pickling
    loaded = pickle.loads(pickle.dumps(sub))
    assert len(loaded) == 3
    with pytest.raises(ValueError):
        buffer.subset(np.zeros(4, dtype=bool))
    with pytest.raises(ValueError):
        buffer.subset(np.ones(3, dtype=bool))


def test_no_context_backward_compatible() -> None:
    buffer = ReplayBuffer(max_episodes=5, discount=0.99, future=0.9)
    for _ in range(3):
        for ts in _create_context_episode(5, np.zeros(3)):
            # plain ExtendedTimeStep, no context field (as for other domains / old buffers)
            plain = ExtendedTimeStep(step_type=ts.step_type, reward=ts.reward, discount=ts.discount,
                                     observation=ts.observation, action=ts.action)
            plain.physics = ts.physics
            buffer.add(plain, meta={'z': np.ones((5,), dtype=np.float32)})
    assert not buffer.has_context
    batch = loaded_batch = pickle.loads(pickle.dumps(buffer)).sample(16)
    assert batch.context is None and batch.next_context is None and batch.future_context is None
    assert set(loaded_batch.meta) == {"z"}
    with pytest.raises(RuntimeError):
        buffer.episode_context()
