# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
"""Ant Wind domain: the gym Ant model as a dm_control task, with an external wind force.

- Observation (gym standard): qpos[2:] (13) + qvel (14) = 27 dims, optionally followed by the
  wind (w cos θ, w sin θ) when `observe_wind=True`.
- Action: 8 motors in [-1, 1], ordered (hip_4, ankle_4, hip_1, ankle_1, hip_2, ankle_2, hip_3, ankle_3).
- Wind: a constant world-frame force on the torso, magnitude * total_mass * g, re-applied before every
  control step (mj_resetData zeroes xfrc_applied). Sampled once per episode (see wind.py).
- Initial state: init_qpos from the XML (z=0.55, ankles at ±1 rad) + small noise, yaw ≈ 0 (fixed heading).
- No termination: episodes last time_limit=50s at control timestep 0.05 -> 1000 steps.
- Rewards only depend on the physics state (so they can be relabelled from stored physics).
"""

import collections
import os
import re
import typing as tp

import numpy as np
from dm_control import mujoco
from dm_control.rl import control
from dm_control.suite import base
from dm_control.utils import rewards

from .wind import CONTEXT_DIM, ContextSampler, WindConfig, WindContext

_DEFAULT_TIME_LIMIT = 50
_CONTROL_TIMESTEP = 0.05
_GRAVITY = 9.81

_WALK_SPEED = 1.0
_RUN_SPEED = 3.0
_STAND_HEIGHT = (0.4, 1.0)
_INIT_YAW_NOISE = 0.1  # rad
_INIT_QPOS_NOISE = 0.1
_INIT_QVEL_NOISE = 0.1

ACTUATOR_ORDER = ("hip_4", "ankle_4", "hip_1", "ankle_1", "hip_2", "ankle_2", "hip_3", "ankle_3")

RewardFn = tp.Callable[["Physics"], float]


def get_model_xml() -> str:
    path = os.path.join(os.path.dirname(__file__), "ant.xml")
    with open(path, "r") as f:
        return f.read()


class Physics(mujoco.Physics):
    """Physics with Ant-specific helpers."""

    def torso_upright(self) -> float:
        """z component of the torso z-axis (1 = upright, -1 = upside down)."""
        return float(self.named.data.xmat['torso', 'zz'])

    def torso_height(self) -> float:
        return float(self.named.data.xpos['torso', 'z'])

    def torso_velocity(self) -> np.ndarray:
        """World-frame linear velocity of the torso (free joint qvel[:3] is world-frame)."""
        return np.array(self.named.data.qvel['root'][:3])

    def xy(self) -> np.ndarray:
        return np.array(self.named.data.xpos['torso'][:2])

    def com(self) -> np.ndarray:
        return np.array(self.named.data.subtree_com['torso'])

    def yaw(self) -> float:
        w, x, y, z = self.named.data.qpos['root'][3:7]
        return float(np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)))

    def total_mass(self) -> float:
        return float(self.named.model.body_subtreemass['torso'])

    def weight(self) -> float:
        return self.total_mass() * _GRAVITY


# # # rewards # # #

def _upright(physics: Physics) -> float:
    # 1 when upright, linearly decreasing to 0 when upside down
    return float(rewards.tolerance(physics.torso_upright(), bounds=(1, float('inf')),
                                   sigmoid='linear', margin=2, value_at_margin=0))


def _stand(physics: Physics) -> float:
    height = rewards.tolerance(physics.torso_height(), bounds=_STAND_HEIGHT, margin=0.2)
    return _upright(physics) * float(height)


def _speed_reward(speed: float, target: float) -> float:
    # 0 when not moving (or moving backward), 1 above target speed
    return float(rewards.tolerance(speed, bounds=(target, float('inf')), margin=target,
                                   value_at_margin=0, sigmoid='linear'))


def stand_reward(physics: Physics) -> float:
    return _stand(physics)


def stay_reward(physics: Physics) -> float:
    """Stand while staying close to the origin: directly fights the wind."""
    dist = float(np.linalg.norm(physics.xy()))
    return _stand(physics) * float(rewards.tolerance(dist, bounds=(0, 0.5), margin=2.0))


def walk_reward(physics: Physics) -> float:
    return _upright(physics) * _speed_reward(float(np.linalg.norm(physics.torso_velocity()[:2])), _WALK_SPEED)


def run_reward(physics: Physics) -> float:
    return _upright(physics) * _speed_reward(float(np.linalg.norm(physics.torso_velocity()[:2])), _RUN_SPEED)


def make_run_dir_reward(angle_deg: float, speed: float = _RUN_SPEED) -> RewardFn:
    theta = np.deg2rad(angle_deg)
    direction = np.array([np.cos(theta), np.sin(theta)])

    def reward(physics: Physics) -> float:
        v = float(physics.torso_velocity()[:2] @ direction)
        return _upright(physics) * _speed_reward(v, speed)
    return reward


def make_vel_reward(vx: float, vy: float) -> RewardFn:
    target = np.array([vx, vy])

    def reward(physics: Physics) -> float:
        err = float(np.linalg.norm(physics.torso_velocity()[:2] - target))
        return _upright(physics) * float(rewards.tolerance(err, bounds=(0, 0.25), margin=1.0))
    return reward


def make_goto_reward(x: float, y: float) -> RewardFn:
    target = np.array([x, y])

    def reward(physics: Physics) -> float:
        dist = float(np.linalg.norm(physics.xy() - target))
        return _upright(physics) * float(rewards.tolerance(dist, bounds=(0, 0.5), margin=3.0))
    return reward


_NUM = r"(-?\d+(?:\.\d+)?)"


def get_reward_fn(task: str) -> RewardFn:
    """Parse a task name (without the domain prefix) into a reward function."""
    fixed: tp.Dict[str, RewardFn] = dict(stand=stand_reward, stay=stay_reward, walk=walk_reward, run=run_reward)
    if task in fixed:
        return fixed[task]
    match = re.fullmatch(r"run" + _NUM, task)
    if match:
        return make_run_dir_reward(float(match.group(1)))
    match = re.fullmatch(r"vel" + _NUM + "_" + _NUM, task)
    if match:
        return make_vel_reward(float(match.group(1)), float(match.group(2)))
    match = re.fullmatch(r"goto" + _NUM + "_" + _NUM, task)
    if match:
        return make_goto_reward(float(match.group(1)), float(match.group(2)))
    raise ValueError(f"Unknown antwind task {task!r} (stand, stay, walk, run, run<deg>, vel<vx>_<vy>, goto<x>_<y>)")


# # # task # # #

def _yaw_quat(yaw: float) -> np.ndarray:
    return np.array([np.cos(yaw / 2), 0.0, 0.0, np.sin(yaw / 2)])


class AntWindTask(base.Task):
    """Ant task with a per-episode wind context applied as an external torso force."""

    def __init__(self, reward_fn: RewardFn, wind: tp.Optional[WindConfig] = None, random: tp.Any = None) -> None:
        super().__init__(random=random)
        self._reward_fn = reward_fn
        self.wind_cfg = WindConfig() if wind is None else wind
        if isinstance(random, (int, np.integer)):
            seed: tp.Optional[int] = int(random)
        else:
            seed = int(self.random.randint(2 ** 31 - 1))
        self._sampler = ContextSampler(self.wind_cfg, seed=seed)
        self._forced: tp.Optional[WindContext] = None
        self._ctx = WindContext(0.0, 0.0)

    # context API
    @property
    def context(self) -> np.ndarray:
        return self._ctx.as_array()

    @property
    def current_context(self) -> WindContext:
        return self._ctx

    @property
    def sampler(self) -> ContextSampler:
        return self._sampler

    def set_context(self, ctx: tp.Optional[WindContext]) -> None:
        """Force the wind from the next reset onward (None resumes sampling)."""
        self._forced = ctx

    def _apply_wind(self, physics: Physics) -> None:
        force = self._ctx.magnitude * physics.weight() * self._ctx.direction
        physics.named.data.xfrc_applied['torso', :2] = force
        physics.named.data.xfrc_applied['torso', 2:] = 0.0

    # dm_control API
    def initialize_episode(self, physics: Physics) -> None:
        self._ctx = self._forced if self._forced is not None else self._sampler.sample()
        init_qpos = np.array(physics.named.model.numeric_data['init_qpos'], dtype=np.float64)
        qpos = init_qpos.copy()
        qpos[7:] += self.random.uniform(-_INIT_QPOS_NOISE, _INIT_QPOS_NOISE, size=qpos[7:].shape)
        qpos[3:7] = _yaw_quat(self.random.uniform(-_INIT_YAW_NOISE, _INIT_YAW_NOISE))
        physics.data.qpos[:] = qpos
        physics.data.qvel[:] = _INIT_QVEL_NOISE * self.random.randn(physics.model.nv)
        self._apply_wind(physics)
        super().initialize_episode(physics)

    def before_step(self, action: tp.Any, physics: Physics) -> None:
        self._apply_wind(physics)
        super().before_step(action, physics)

    def get_observation(self, physics: Physics) -> tp.Dict[str, np.ndarray]:
        obs = collections.OrderedDict()
        obs['position'] = np.array(physics.data.qpos[2:])
        obs['velocity'] = np.array(physics.data.qvel)
        if self.wind_cfg.observe_wind:
            obs['wind'] = self.context[:2].astype(np.float64)
        return obs

    def get_reward(self, physics: Physics) -> float:
        return self._reward_fn(physics)


def make(task: str,
         task_kwargs: tp.Optional[tp.Dict[str, tp.Any]] = None,
         environment_kwargs: tp.Optional[tp.Dict[str, tp.Any]] = None,
         visualize_reward: bool = False) -> control.Environment:
    task_kwargs = dict(task_kwargs or {})
    time_limit = task_kwargs.pop("time_limit", _DEFAULT_TIME_LIMIT)
    wind = task_kwargs.pop("wind", None)
    random = task_kwargs.pop("random", None)
    if task_kwargs:
        raise ValueError(f"Unexpected task kwargs for antwind: {list(task_kwargs)}")
    physics = Physics.from_xml_string(get_model_xml())
    ant_task = AntWindTask(get_reward_fn(task), wind=wind, random=random)
    ant_task.visualize_reward = visualize_reward
    environment_kwargs = environment_kwargs or {}
    return control.Environment(physics, ant_task, time_limit=time_limit,
                               control_timestep=_CONTROL_TIMESTEP, **environment_kwargs)


__all__ = ["make", "Physics", "AntWindTask", "get_reward_fn", "CONTEXT_DIM", "ACTUATOR_ORDER"]
