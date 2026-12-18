# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
"""Episode rollouts under a fixed context, recording what the diagnostics need."""
import dataclasses
import typing as tp

import numpy as np

from .protocols import FBAdapter


@dataclasses.dataclass
class EpisodeRecord:
    rewards: np.ndarray          # (T,)
    disc_returns: np.ndarray     # (T,) G_t = sum_k gamma^k r_{t+k}
    q_hat: np.ndarray            # (T,) Q(s_t, a_t, z), NaN if unavailable
    xy: np.ndarray               # (T+1, 2) torso xy (NaN if unavailable)
    velocity: np.ndarray         # (T, 2) world-frame xy velocity (NaN if unavailable)
    upright: np.ndarray          # (T,) torso upright (NaN if unavailable)
    wind: np.ndarray             # (3,) context [w cos, w sin, w] (NaN if unavailable)
    obs: np.ndarray              # (T, obs_dim)
    actions: np.ndarray          # (T, action_dim)
    next_obs: np.ndarray         # (T, obs_dim)
    next_goal: tp.Optional[np.ndarray]  # (T, goal_dim) if the env provides goals
    contexts: tp.Optional[np.ndarray]   # (T, 3) if the env provides contexts

    @property
    def ret(self) -> float:
        return float(self.rewards.sum())

    @property
    def disc_return(self) -> float:
        return float(self.disc_returns[0]) if len(self.disc_returns) else 0.0

    def __len__(self) -> int:
        return len(self.rewards)


def discounted_returns(rewards: np.ndarray, gamma: float) -> np.ndarray:
    out = np.zeros(len(rewards), dtype=np.float64)
    acc = 0.0
    for t in range(len(rewards) - 1, -1, -1):
        acc = rewards[t] + gamma * acc
        out[t] = acc
    return out


def default_probe(env: tp.Any) -> tp.Dict[str, np.ndarray]:
    """Torso xy, world xy velocity and uprightness from a dm_control physics with a free joint 'root'."""
    nan2 = np.full(2, np.nan)
    try:
        physics = env.physics
        named = physics.named.data
        xy = np.array(named.qpos["root"][:2], dtype=np.float64)
        vel = np.array(named.qvel["root"][:2], dtype=np.float64)  # free-joint linear velocity is world frame
        try:
            up = float(named.xmat["torso", "zz"])
        except Exception:  # pylint: disable=broad-except
            up = np.nan
        return {"xy": xy, "velocity": vel, "upright": np.array(up)}
    except Exception:  # pylint: disable=broad-except
        return {"xy": nan2, "velocity": nan2, "upright": np.array(np.nan)}


def set_env_context(env: tp.Any, ctx: tp.Any) -> None:
    """Forces the wind for the next reset if the env supports it (accepts EvalContext or WindContext)."""
    if ctx is None or not hasattr(env, "set_context"):
        return
    wind = ctx
    if hasattr(ctx, "to_wind"):
        try:
            wind = ctx.to_wind()
        except ImportError:  # wind module unavailable (e.g. stub envs in tests)
            wind = ctx
    env.set_context(wind)


def rollout(
    agent: FBAdapter,
    env: tp.Any,
    ctx: tp.Any,
    task_reward: tp.Optional[tp.Any],
    z: np.ndarray,
    n_episodes: int = 1,
    gamma: float = 0.98,
    max_steps: tp.Optional[int] = None,
    probe: tp.Callable[[tp.Any], tp.Dict[str, np.ndarray]] = default_probe,
    compute_q: bool = True,
) -> tp.List[EpisodeRecord]:
    """Runs ``n_episodes`` with a fixed z under context ``ctx``.

    task_reward: object with ``from_env(env)``; None uses the env's own reward.
    The reward at step t is evaluated on the state reached after a_t (as in the replay buffer).
    """
    set_env_context(env, ctx)
    records = []
    for _ in range(n_episodes):
        ts = env.reset()
        obs_l, act_l, nobs_l, ngoal_l, ctx_l, rew_l = [], [], [], [], [], []
        p0 = probe(env)
        xy_l, vel_l, up_l = [p0["xy"]], [], []
        steps = 0
        while not ts.last():
            context = getattr(ts, "context", None)
            action = agent.act(ts.observation, z, context)
            obs_l.append(np.asarray(ts.observation, dtype=np.float32))
            act_l.append(np.asarray(action, dtype=np.float32))
            ctx_l.append(None if context is None else np.asarray(context, dtype=np.float32))
            ts = env.step(action)
            nobs_l.append(np.asarray(ts.observation, dtype=np.float32))
            goal = getattr(ts, "goal", None)
            ngoal_l.append(None if goal is None else np.asarray(goal, dtype=np.float32))
            if task_reward is None:
                rew_l.append(float(ts.reward))
            else:
                rew_l.append(float(task_reward.from_env(env)))
            p = probe(env)
            xy_l.append(p["xy"])
            vel_l.append(p["velocity"])
            up_l.append(float(p["upright"]))
            steps += 1
            if max_steps is not None and steps >= max_steps:
                break
        rewards = np.asarray(rew_l, dtype=np.float64)
        obs, actions = np.stack(obs_l), np.stack(act_l)
        contexts = None if any(c is None for c in ctx_l) else np.stack(ctx_l)  # type: ignore
        if compute_q:
            try:
                q_hat = agent.q(obs, actions, z, contexts).astype(np.float64)
            except Exception:  # pylint: disable=broad-except
                q_hat = np.full(len(rewards), np.nan)
        else:
            q_hat = np.full(len(rewards), np.nan)
        wind = contexts[0] if contexts is not None else (
            ctx.as_array() if hasattr(ctx, "as_array") else np.full(3, np.nan))
        records.append(EpisodeRecord(
            rewards=rewards,
            disc_returns=discounted_returns(rewards, gamma),
            q_hat=q_hat,
            xy=np.stack(xy_l), velocity=np.stack(vel_l), upright=np.asarray(up_l),
            wind=np.asarray(wind, dtype=np.float32),
            obs=obs, actions=actions, next_obs=np.stack(nobs_l),
            next_goal=None if any(g is None for g in ngoal_l) else np.stack(ngoal_l),  # type: ignore
            contexts=contexts,
        ))
    return records
