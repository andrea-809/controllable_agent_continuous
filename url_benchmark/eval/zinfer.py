# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
"""Sources of the task vector z, used to localize failures:

- ``train_mix``: z = E[r B] on labelled transitions from the training buffer (training winds).
  This is the zero-shot setting.
- ``test_wind``: same estimator, on transitions collected under the test wind.
- ``oracle_z``: CEM search over the sphere maximizing the Monte-Carlo return under the test wind
  (upper bound for the policy family pi(., z)).
- ``random``: z sampled from the agent's training prior (lower-bound sanity check).

Reading: test_wind ~ train_mix << oracle_z  => z-inference (B) bottleneck;
oracle_z poor as well => F / pi bottleneck.
"""
import dataclasses
import typing as tp

import numpy as np

from .contexts import angle_from_context, quadrant_of
from .protocols import FBAdapter
from .rollout import default_probe, rollout, set_env_context

Z_SOURCES = ("train_mix", "test_wind", "oracle_z", "random", "goal")


@dataclasses.dataclass
class LabelledSamples:
    goal: np.ndarray                 # (N, goal_dim) inputs of B (next_goal if the buffer has goals else next_obs)
    reward: np.ndarray               # (N,)
    context: tp.Optional[np.ndarray]  # (N, 3)
    obs: tp.Optional[np.ndarray] = None
    action: tp.Optional[np.ndarray] = None
    next_obs: tp.Optional[np.ndarray] = None
    discount: tp.Optional[np.ndarray] = None


@dataclasses.dataclass
class ZResult:
    z: np.ndarray
    source: str
    raw_norm: float = float("nan")  # ||E[rB]||, to rescale F.z into reward units
    score: float = float("nan")     # oracle_z: best MC return found


# # # replay buffer access # # #

def episode_mask_from_context(replay_loader: tp.Any,
                              quadrants: tp.Optional[tp.Sequence[int]] = None,
                              context_filter: tp.Optional[tp.Callable[[np.ndarray], bool]] = None) -> np.ndarray:
    """Boolean mask over stored episodes, from the per-episode wind context (first real step)."""
    n = len(replay_loader)
    if quadrants is None and context_filter is None:
        return np.ones(n, dtype=bool)
    storage = replay_loader._storage  # pylint: disable=protected-access
    if "context" not in storage:
        raise ValueError("The replay buffer does not store a 'context' field: cannot filter by wind")
    ctx = storage["context"][:n, 1]
    mask = np.ones(n, dtype=bool)
    if quadrants is not None:
        q = np.array([quadrant_of(a) for a in angle_from_context(ctx)])
        mask &= np.isin(q, list(quadrants))
    if context_filter is not None:
        mask &= np.array([bool(context_filter(c)) for c in ctx])
    return mask


def sample_labelled(
    replay_loader: tp.Any,
    reward: tp.Any,
    n: int = 5120,
    quadrants: tp.Optional[tp.Sequence[int]] = None,
    context_filter: tp.Optional[tp.Callable[[np.ndarray], bool]] = None,
    use_goal: tp.Optional[bool] = None,
    rng: tp.Optional[np.random.RandomState] = None,
    with_transitions: bool = False,
) -> LabelledSamples:
    """Samples n transitions (optionally from episodes whose wind passes the filters) and relabels
    them with ``reward.from_physics`` (reward=None keeps the stored reward)."""
    rng = np.random.RandomState(0) if rng is None else rng
    storage = replay_loader._storage  # pylint: disable=protected-access
    lengths = np.asarray(replay_loader._episodes_length[:len(replay_loader)])  # pylint: disable=protected-access
    mask = episode_mask_from_context(replay_loader, quadrants, context_filter)
    eps = np.where(mask & (lengths > 0))[0]
    if not eps.size:
        raise ValueError("No episode matches the context filter")
    p = lengths[eps] / lengths[eps].sum()
    ep_idx = rng.choice(eps, size=n, p=p)
    step_idx = rng.randint(0, lengths[ep_idx]) + 1
    if use_goal is None:
        use_goal = "goal" in storage
    goal = storage["goal" if use_goal else "observation"][ep_idx, step_idx]
    if reward is None:
        r = storage["reward"][ep_idx, step_idx].reshape(-1)
    else:
        phy = storage["physics"][ep_idx, step_idx]
        r = np.array([reward.from_physics(x) for x in phy], dtype=np.float32)
    context = storage["context"][ep_idx, step_idx] if "context" in storage else None
    out = LabelledSamples(goal=np.asarray(goal, np.float32), reward=r.astype(np.float32), context=context)
    if with_transitions:
        out.obs = storage["observation"][ep_idx, step_idx - 1]
        out.action = storage["action"][ep_idx, step_idx]
        out.next_obs = storage["observation"][ep_idx, step_idx]
        out.discount = getattr(replay_loader, "_discount", 0.98) * storage["discount"][ep_idx, step_idx].reshape(-1)
    return out


# # # test-wind buffer # # #

@dataclasses.dataclass
class TestBuffer:
    """Small buffer of transitions collected under one fixed context."""
    obs: np.ndarray
    action: np.ndarray
    next_obs: np.ndarray
    next_goal: tp.Optional[np.ndarray]
    context: tp.Optional[np.ndarray]
    rewards: tp.Dict[str, np.ndarray]   # task name -> (N,)
    xy: np.ndarray

    def __len__(self) -> int:
        return len(self.obs)

    def goal(self) -> np.ndarray:
        return self.next_goal if self.next_goal is not None else self.next_obs

    def labelled(self, task: str) -> LabelledSamples:
        return LabelledSamples(goal=self.goal(), reward=self.rewards[task], context=self.context,
                               obs=self.obs, action=self.action, next_obs=self.next_obs)


def collect_test_buffer(
    env: tp.Any,
    ctx: tp.Any,
    n_steps: int,
    reward_fns: tp.Mapping[str, tp.Any],
    policy: tp.Optional[tp.Callable[[np.ndarray, tp.Any], np.ndarray]] = None,
    rng: tp.Optional[np.random.RandomState] = None,
    probe: tp.Callable[[tp.Any], tp.Dict[str, np.ndarray]] = default_probe,
) -> TestBuffer:
    """Collects n_steps transitions under ``ctx`` with ``policy(obs, time_step)`` (default: uniform random),
    computing every task reward online (reward_fns values with from_env(env), or None for env reward)."""
    rng = np.random.RandomState(0) if rng is None else rng
    spec = env.action_spec()
    lo, hi = np.broadcast_to(spec.minimum, spec.shape), np.broadcast_to(spec.maximum, spec.shape)
    set_env_context(env, ctx)
    data: tp.Dict[str, list] = {k: [] for k in ("obs", "action", "next_obs", "next_goal", "context", "xy")}
    rewards: tp.Dict[str, list] = {k: [] for k in reward_fns}
    ts = env.reset()
    while len(data["obs"]) < n_steps:
        if ts.last():
            ts = env.reset()
        action = policy(ts.observation, ts) if policy is not None else rng.uniform(lo, hi).astype(np.float32)
        context = getattr(ts, "context", None)
        data["obs"].append(np.asarray(ts.observation, np.float32))
        data["action"].append(np.asarray(action, np.float32))
        data["context"].append(context)
        ts = env.step(action)
        data["next_obs"].append(np.asarray(ts.observation, np.float32))
        data["next_goal"].append(getattr(ts, "goal", None))
        data["xy"].append(probe(env)["xy"])
        for name, fn in reward_fns.items():
            rewards[name].append(float(ts.reward) if fn is None else float(fn.from_env(env)))

    def _stack(key: str) -> tp.Optional[np.ndarray]:
        vals = data[key]
        if any(v is None for v in vals):
            return None
        return np.stack(vals).astype(np.float32)
    return TestBuffer(obs=_stack("obs"), action=_stack("action"), next_obs=_stack("next_obs"),  # type: ignore
                      next_goal=_stack("next_goal"), context=_stack("context"),
                      rewards={k: np.asarray(v, np.float32) for k, v in rewards.items()},
                      xy=np.stack(data["xy"]))


# # # z sources # # #

def infer_from_samples(agent: FBAdapter, samples: LabelledSamples, source: str) -> ZResult:
    z = agent.infer_z(samples.goal, samples.reward, samples.context)
    try:
        raw = agent.raw_z_norm(samples.goal, samples.reward, samples.context)
    except Exception:  # pylint: disable=broad-except
        raw = float("nan")
    return ZResult(z=z, source=source, raw_norm=raw)


def oracle_z(
    agent: FBAdapter,
    env: tp.Any,
    ctx: tp.Any,
    task_reward: tp.Optional[tp.Any],
    init_z: tp.Optional[np.ndarray] = None,
    iterations: int = 3,
    population: int = 8,
    elites: int = 2,
    episode_steps: int = 200,
    init_std: float = 1.0,
    gamma: float = 0.98,
    seed: int = 0,
) -> ZResult:
    """Cross-entropy search over z (projected on the agent's z sphere) maximizing the
    undiscounted return of short rollouts under ``ctx``. Cheap by default: 3 x 8 rollouts of 200 steps."""
    rng = np.random.RandomState(seed)
    d = agent.z_dim
    mean = np.zeros(d) if init_z is None else np.asarray(init_z, np.float64)
    std = np.full(d, init_std)  # per-coordinate scale ~1 on the sqrt(d) sphere
    best_z, best = None, -np.inf
    for _ in range(iterations):
        cands = agent.project_z((mean + std * rng.randn(population, d)).astype(np.float32))
        if init_z is not None and best_z is None:
            cands[0] = agent.project_z(np.asarray(init_z, np.float32))
        scores = []
        for z in cands:
            rec = rollout(agent, env, ctx, task_reward, z, n_episodes=1, gamma=gamma,
                          max_steps=episode_steps, compute_q=False)[0]
            scores.append(rec.ret)
        scores_np = np.asarray(scores)
        order = np.argsort(-scores_np)
        if scores_np[order[0]] > best:
            best, best_z = float(scores_np[order[0]]), cands[order[0]].copy()
        elite = cands[order[:elites]]
        mean = elite.mean(0)
        std = elite.std(0) + 1e-2
    assert best_z is not None
    return ZResult(z=best_z, source="oracle_z", score=best)


def infer_z(
    agent: FBAdapter,
    source: str,
    *,
    task: tp.Optional[str] = None,
    task_reward: tp.Optional[tp.Any] = None,
    replay_loader: tp.Any = None,
    train_quadrants: tp.Optional[tp.Sequence[int]] = None,
    num_samples: int = 5120,
    test_buffer: tp.Optional[TestBuffer] = None,
    env: tp.Any = None,
    ctx: tp.Any = None,
    goal: tp.Optional[np.ndarray] = None,
    oracle_kwargs: tp.Optional[tp.Dict[str, tp.Any]] = None,
    seed: int = 0,
) -> ZResult:
    """Dispatch over Z_SOURCES."""
    if source == "train_mix":
        if replay_loader is None:
            raise ValueError("train_mix requires a replay_loader")
        samples = sample_labelled(replay_loader, task_reward, n=num_samples, quadrants=train_quadrants,
                                  use_goal=agent.goal_space is not None, rng=np.random.RandomState(seed))
        return infer_from_samples(agent, samples, source)
    if source == "test_wind":
        if test_buffer is None or task is None:
            raise ValueError("test_wind requires a test_buffer and a task name")
        return infer_from_samples(agent, test_buffer.labelled(task), source)
    if source == "oracle_z":
        if env is None:
            raise ValueError("oracle_z requires an env")
        return oracle_z(agent, env, ctx, task_reward, seed=seed, **(oracle_kwargs or {}))
    if source == "random":
        rng_z = np.random.RandomState(seed).randn(agent.z_dim).astype(np.float32)
        return ZResult(z=agent.project_z(rng_z), source=source)
    if source == "goal":
        if goal is None:
            raise ValueError("goal source requires a goal")
        return ZResult(z=agent.goal_z(goal), source=source)
    raise ValueError(f"Unknown z source {source!r}, expected one of {Z_SOURCES}")
