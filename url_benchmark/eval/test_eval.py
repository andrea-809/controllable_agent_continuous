# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
import copy
import dataclasses
import math
import typing as tp

import numpy as np
import pandas as pd
import pytest
import torch
import torch.nn.functional as F
from dm_env import specs

from url_benchmark.agent import fb_ddpg
from url_benchmark.eval import aggregate, contexts, diagnostics, runner, zinfer
from url_benchmark.eval.protocols import FBAdapter
from url_benchmark.eval.rollout import EpisodeRecord, discounted_returns

OBS, ACT, ZD = 4, 3, 8


def make_agent(obs_dim: int = OBS, action_dim: int = ACT, goal_space: tp.Optional[str] = None) -> tp.Any:
    cfg = fb_ddpg.FBDDPGAgentConfig(
        obs_shape=(obs_dim,), action_shape=(action_dim,), obs_type="state", device="cpu", num_expl_steps=1,
        goal_space=goal_space, hidden_dim=32, backward_hidden_dim=32, feature_dim=32, z_dim=ZD, batch_size=16,
        use_tb=True, use_wandb=False, use_hiplog=False, update_encoder=False,
    )
    torch.manual_seed(0)
    return fb_ddpg.FBDDPGAgent(**dataclasses.asdict(cfg))


# # # stub env # # #

@dataclasses.dataclass
class _TS:
    observation: np.ndarray
    reward: float
    context: np.ndarray
    is_last: bool

    def last(self) -> bool:
        return self.is_last


class StubEnv:
    """2D point pushed by the action and by a constant 'wind'; reward = x velocity."""

    def __init__(self, length: int = 20) -> None:
        self.length = length
        self.wind = np.zeros(3, np.float32)
        self.pos = np.zeros(2)
        self.vel = np.zeros(2)
        self.t = 0

    def set_context(self, ctx: tp.Any) -> None:
        th = math.radians(ctx.angle_deg)
        w = ctx.magnitude
        self.wind = np.array([w * math.cos(th), w * math.sin(th), w], np.float32)

    def action_spec(self) -> specs.BoundedArray:
        return specs.BoundedArray((ACT,), np.float32, -1.0, 1.0)

    def _obs(self) -> np.ndarray:
        return np.concatenate([self.pos, self.vel]).astype(np.float32)

    def reset(self) -> _TS:
        self.pos, self.vel, self.t = np.zeros(2), np.zeros(2), 0
        return _TS(self._obs(), 0.0, self.wind.copy(), False)

    def step(self, action: np.ndarray) -> _TS:
        self.vel = 0.1 * np.asarray(action[:2], np.float64) + 0.05 * self.wind[:2]
        self.pos = self.pos + self.vel
        self.t += 1
        return _TS(self._obs(), float(self.vel[0]), self.wind.copy(), self.t >= self.length)


def stub_probe(env: StubEnv) -> tp.Dict[str, np.ndarray]:
    return {"xy": env.pos.copy(), "velocity": env.vel.copy(), "upright": np.array(1.0)}


class EnvReward:
    """Reward computed from the stub env state (x velocity); from_physics reads physics[0]."""

    def from_env(self, env: StubEnv) -> float:
        return float(env.vel[0])

    def from_physics(self, physics: np.ndarray) -> float:
        return float(physics[0])


class FakeBuffer:
    """Mimics ReplayBuffer storage layout: (episodes, T+1, dim), index 0 is the dummy transition."""

    def __init__(self, n_eps: int = 8, T: int = 10, seed: int = 0) -> None:
        rng = np.random.RandomState(seed)
        angles = np.arange(n_eps) * 360.0 / n_eps + 10.0
        ctx = np.stack([np.cos(np.deg2rad(angles)), np.sin(np.deg2rad(angles)), np.ones(n_eps)], 1)
        self._storage = {
            "observation": rng.randn(n_eps, T + 1, OBS).astype(np.float32),
            "action": rng.uniform(-1, 1, (n_eps, T + 1, ACT)).astype(np.float32),
            "reward": rng.randn(n_eps, T + 1, 1).astype(np.float32),
            "discount": np.ones((n_eps, T + 1, 1), np.float32),
            "physics": rng.randn(n_eps, T + 1, 3).astype(np.float32),
            "context": np.repeat(ctx[:, None, :], T + 1, 1).astype(np.float32),
        }
        self._episodes_length = np.full(n_eps, T, np.int32)
        self._discount = 0.98
        self.angles = angles

    def __len__(self) -> int:
        return len(self._episodes_length)


# # # contexts # # #

def test_quadrant_split_covers_circle() -> None:
    ctxs = contexts.make_quadrant_split(3, step_deg=15, magnitudes=(1.0,))
    angles = sorted(c.angle_deg for c in ctxs)
    assert len(angles) == 24 and len(set(angles)) == 24
    np.testing.assert_allclose(np.diff(angles), 15)
    splits = {c.angle_deg: c.split for c in ctxs}
    assert splits[270.0] == "boundary" and splits[0.0] == "boundary"
    assert all(splits[a] == "ood" for a in (285.0, 300.0, 315.0, 330.0, 345.0))
    assert sum(s == "id" for s in splits.values()) == 17
    # offset grid: no boundary, exact 1/4 held out
    ctxs = contexts.make_quadrant_split(1, step_deg=15, magnitudes=(0.5, 1.0), offset_deg=7.5)
    assert {c.split for c in ctxs} == {"id", "ood"}
    assert sum(c.split == "ood" for c in ctxs) == 12
    assert all((c.split == "ood") == (90 <= c.angle_deg < 180) for c in ctxs)


def test_angle_from_context_roundtrip() -> None:
    c = contexts.EvalContext(angle_deg=300.0, magnitude=0.7, split="ood")
    assert contexts.angle_from_context(c.as_array()) == pytest.approx(300.0)
    assert contexts.quadrant_of(359.9) == 3 and contexts.quadrant_of(360.0) == 0


# # # adapter / z inference # # #

def test_infer_z_matches_definition() -> None:
    agent = make_agent()
    ad = FBAdapter(agent)
    goal = np.random.RandomState(0).randn(512, OBS).astype(np.float32)
    with torch.no_grad():
        B = agent.backward_net(torch.as_tensor(goal))
    reward = B[:, 2].numpy()  # reward = one coordinate of B
    z = ad.infer_z(goal, reward)
    expected = math.sqrt(ZD) * F.normalize((torch.as_tensor(reward)[None] @ B) / len(goal), dim=1)[0].numpy()
    assert diagnostics.z_alignment(z, expected) > 0.999
    assert np.linalg.norm(z) == pytest.approx(math.sqrt(ZD), rel=1e-4)
    assert ad.raw_z_norm(goal, reward) > 0


def test_adapter_q_and_act() -> None:
    ad = FBAdapter(make_agent())
    obs = np.random.randn(5, OBS).astype(np.float32)
    act = np.random.uniform(-1, 1, (5, ACT)).astype(np.float32)
    z = ad.sample_z(1)[0]
    assert ad.q(obs, act, z).shape == (5,)
    a = ad.act(obs[0], z)
    assert a.shape == (ACT,) and np.all(np.abs(a) <= 1)


def test_sample_labelled_filters_quadrants() -> None:
    buf = FakeBuffer()
    s = zinfer.sample_labelled(buf, EnvReward(), n=200, quadrants=[0, 1, 2], rng=np.random.RandomState(1),
                               with_transitions=True)
    q = [contexts.quadrant_of(a) for a in contexts.angle_from_context(s.context)]
    assert set(q) <= {0, 1, 2} and len(set(q)) == 3
    assert s.goal.shape == (200, OBS) and s.reward.shape == (200,) and s.obs.shape == (200, OBS)
    with pytest.raises(ValueError):
        zinfer.sample_labelled(buf, None, n=10, context_filter=lambda c: False)


# # # diagnostics # # #

def test_fb_loss_eval_matches_update_fb() -> None:
    agent = make_agent()
    clone = copy.deepcopy(agent)
    rng = np.random.RandomState(0)
    n = 16
    obs, next_obs = (torch.as_tensor(rng.randn(n, OBS), dtype=torch.float32) for _ in range(2))
    action = torch.as_tensor(rng.uniform(-1, 1, (n, ACT)), dtype=torch.float32)
    discount = torch.full((n, 1), 0.98)
    z = agent.sample_z(n)
    params_before = [p.clone() for p in clone.forward_net.parameters()] + [p.clone() for p in clone.backward_net.parameters()]
    torch.manual_seed(123)
    metrics = agent.update_fb(obs, action, discount, next_obs, next_obs, z, step=1000)
    torch.manual_seed(123)
    ev = diagnostics.fb_loss_eval(clone, obs, action, discount, next_obs, None, z, step=1000)
    for key in ("fb_diag", "fb_offdiag", "orth_loss", "orth_l2", "orth_linf"):
        assert ev[key] == pytest.approx(metrics[key], rel=1e-5, abs=1e-6), key
    params_after = list(clone.forward_net.parameters()) + list(clone.backward_net.parameters())
    assert all(torch.equal(a, b) for a, b in zip(params_before, params_after))


def test_discounted_returns_and_q_mc_error() -> None:
    T, g = 50, 0.9
    G = discounted_returns(np.ones(T), g)
    assert G[0] == pytest.approx((1 - g ** T) / (1 - g))
    assert G[-1] == pytest.approx(1.0)
    rec = EpisodeRecord(rewards=np.ones(T), disc_returns=G, q_hat=G.copy(), xy=np.zeros((T + 1, 2)),
                        velocity=np.zeros((T, 2)), upright=np.ones(T), wind=np.zeros(3), obs=np.zeros((T, 1)),
                        actions=np.zeros((T, 1)), next_obs=np.zeros((T, 1)), next_goal=None, contexts=None)
    err = diagnostics.q_mc_error([rec], g)
    assert err["q_mc_bias"] == pytest.approx(0) and err["q_mc_corr"] == pytest.approx(1)
    rec.q_hat = 2 * G
    err = diagnostics.q_mc_error([rec], g)
    assert err["q_mc_scale"] == pytest.approx(0.5) and err["q_mc_relmae_scaled"] == pytest.approx(0, abs=1e-9)
    assert diagnostics.q_mc_error([rec], g, z_scale=0.5)["q_mc_bias"] == pytest.approx(0, abs=1e-9)


def test_cka_mmd_shift() -> None:
    rng = np.random.RandomState(0)
    X = rng.randn(300, 6)
    Q, _ = np.linalg.qr(rng.randn(6, 6))
    assert diagnostics.linear_cka(X, X) == pytest.approx(1.0)
    assert diagnostics.linear_cka(X, X @ Q) == pytest.approx(1.0)
    assert diagnostics.linear_cka(X, rng.randn(300, 6)) < 0.2
    assert diagnostics.rbf_mmd(X, X) == pytest.approx(0.0, abs=1e-10)
    assert diagnostics.rbf_mmd(X, X + 3.0) > 0.1
    same = diagnostics.embedding_shift(X, X)
    shifted = diagnostics.embedding_shift(X, X + 3.0)
    assert same["b_mahalanobis_ratio"] == pytest.approx(1.0)
    assert shifted["b_mahalanobis_ratio"] > 2 and shifted["b_mean_shift"] > same["b_mean_shift"]
    o = diagnostics.orthonormality(np.eye(4)[np.arange(400) % 4] * 2.0)  # E[BB^T] = I
    assert o["orth_l2"] == pytest.approx(0.0, abs=1e-9)


def test_behavior_metrics() -> None:
    T = 10
    rec = EpisodeRecord(rewards=np.zeros(T), disc_returns=np.zeros(T), q_hat=np.zeros(T),
                        xy=np.cumsum(np.tile([[0.0, 1.0]], (T + 1, 1)), 0), velocity=np.tile([[0.0, 1.0]], (T, 1)),
                        upright=np.ones(T), wind=np.array([0.0, 2.0, 2.0]), obs=np.zeros((T, 1)),
                        actions=np.zeros((T, 1)), next_obs=np.zeros((T, 1)), next_goal=None, contexts=None)
    m = diagnostics.behavior_metrics(rec, task_direction_deg=0.0)
    assert m["heading_err"] == pytest.approx(90.0) and m["drift_v"] == pytest.approx(1.0)
    assert m["progress_v"] == pytest.approx(0.0) and m["upright_frac"] == 1.0


# # # aggregation # # #

def test_iqm_ci_and_prob_improvement() -> None:
    df = pd.DataFrame({"agent": "a", "task": "t", "norm_return": np.arange(100, dtype=float)})
    out = aggregate.iqm_ci(df, by=["agent"], n_boot=200)
    assert out.iqm.iloc[0] == pytest.approx(49.5)
    assert out.ci_low.iloc[0] < 49.5 < out.ci_high.iloc[0]
    b = df.assign(norm_return=df.norm_return + 1000)
    assert aggregate.prob_improvement(b, df) == pytest.approx(1.0)
    assert aggregate.prob_improvement(df, df) == pytest.approx(0.5)
    ref = pd.DataFrame({"task": ["t"], "ref_return": [10.0], "rand_return": [0.0]})
    n = aggregate.normalize(df.assign(**{"return": 5.0}), ref, keys=["task"])
    assert (n.norm_return == 0.5).all()


# # # runner # # #

def test_runner_smoke(tmp_path: tp.Any) -> None:
    agent = make_agent()
    ctxs = contexts.make_quadrant_split(3, step_deg=90, magnitudes=(1.0,), offset_deg=45)
    df = runner.evaluate(agent, lambda: StubEnv(length=15), ctxs, {"xvel": EnvReward()},
                         z_sources=("train_mix", "test_wind", "random", "oracle_z"), n_episodes=2, seed=0,
                         replay_loader=FakeBuffer(), heldout_quadrant=3, test_buffer_steps=64,
                         num_inference_samples=128, probe=stub_probe,
                         oracle_kwargs=dict(iterations=1, population=3, elites=1, episode_steps=10))
    assert list(df.columns[:len(runner.COLUMNS)]) == list(runner.COLUMNS)
    assert len(df) == 4 * 4 * 2  # contexts x z_sources x episodes
    assert set(df.split) == {"id", "ood"}
    assert df["return"].notna().all() and df["fb_offdiag"].notna().all() and df["b_mmd"].notna().all()
    np.testing.assert_allclose(df[df.z_source == "train_mix"].z_cos_trainmix, 1.0, rtol=1e-5)
    assert df[df.z_source == "oracle_z"].oracle_score.notna().all()
    paths = runner.write_results(df, tmp_path)
    back = pd.read_csv(paths["results"])
    assert list(back.columns[:len(runner.COLUMNS)]) == list(runner.COLUMNS)
    assert len(pd.read_csv(paths["diagnostics"])) == 4
    from url_benchmark.eval import plots
    plots.polar_return(df, "xvel", 3, z_source="train_mix", out=tmp_path / "polar.png")
    plots.id_vs_ood_bar(df, out=tmp_path / "bar.png")
    plots.magnitude_curve(df, "xvel", out=tmp_path / "mag.png")
    plots.diag_heatmap(df.attrs["diagnostics"], list(runner.CTX_DIAG_COLUMNS), out=tmp_path / "heat.png")
    assert (tmp_path / "polar.png").exists() and (tmp_path / "heat.png").exists()
    assert not aggregate.id_ood_gap(df).empty


# # # Ant Wind integration (requires the ENV workstream) # # #

def test_antwind_integration() -> None:
    wind_mod = pytest.importorskip("url_benchmark.custom_dmc_tasks.wind")
    from url_benchmark import dmc

    def env_factory() -> tp.Any:
        return dmc.make("antwind_stand", obs_type="states", seed=0,
                        wind=wind_mod.WindConfig(split="quadrant_holdout_3", phase="all"))
    try:
        env = env_factory()
    except (TypeError, KeyError, ValueError, NotImplementedError) as e:
        pytest.skip(f"antwind env not available yet: {e}")
    obs_dim = env.observation_spec().shape[0]
    act_dim = env.action_spec().shape[0]
    agent = make_agent(obs_dim, act_dim)
    ctxs = [contexts.EvalContext(45.0, 0.5, "id"), contexts.EvalContext(315.0, 0.5, "ood")]
    df = runner.evaluate(agent, env_factory, ctxs, ["antwind_stand"], z_sources=("random", "test_wind"),
                         n_episodes=1, seed=0, heldout_quadrant=3, max_steps=20, test_buffer_steps=40)
    assert len(df) == 4 and df["return"].notna().all()
    assert df["displacement"].notna().all()
    # wind applied: the stored context follows the forced context
    assert df.groupby("ctx_angle").drift_v.first().notna().all()


def test_runner_parallel_matches_sequential() -> None:
    """workers > 1 evaluates contexts in spawned processes: results must be identical"""
    import functools
    agent = make_agent()
    ctxs = contexts.make_quadrant_split(3, step_deg=90, magnitudes=(1.0,), offset_deg=45)
    kwargs = dict(z_sources=("train_mix", "test_wind"), n_episodes=1, seed=3, replay_loader=FakeBuffer(),
                  heldout_quadrant=3, test_buffer_steps=32, num_inference_samples=64, probe=stub_probe)
    factory = functools.partial(StubEnv, length=12)
    seq = runner.evaluate(agent, factory, ctxs, {"xvel": EnvReward()}, workers=1, **kwargs)  # type: ignore
    par = runner.evaluate(agent, factory, ctxs, {"xvel": EnvReward()}, workers=2, **kwargs)  # type: ignore
    pd.testing.assert_frame_equal(seq, par)
    pd.testing.assert_frame_equal(seq.attrs["diagnostics"], par.attrs["diagnostics"])
    with pytest.raises(ValueError, match="picklable"):
        runner.evaluate(agent, lambda: StubEnv(length=12), ctxs, {"xvel": EnvReward()}, workers=2, **kwargs)  # type: ignore


def test_runner_context_fb_diagnostics() -> None:
    """context-aware agents get the true wind in every network call, diagnostics included"""
    from url_benchmark.agent import context_fb
    cfg = context_fb.ContextFBAgentConfig(
        obs_shape=(OBS,), action_shape=(ACT,), obs_type="state", device="cpu", num_expl_steps=1, goal_space=None,
        hidden_dim=32, backward_hidden_dim=32, feature_dim=32, z_dim=ZD, batch_size=16, use_tb=False,
        use_wandb=False, use_hiplog=False, update_encoder=False, ctx_in_backward=True)
    torch.manual_seed(0)
    agent = context_fb.ContextFBAgent(**dataclasses.asdict(cfg))
    ctxs = contexts.make_quadrant_split(3, step_deg=180, magnitudes=(1.0,), offset_deg=45)
    df = runner.evaluate(agent, lambda: StubEnv(length=10), ctxs, {"xvel": EnvReward()},
                         z_sources=("train_mix", "test_wind"), seed=0, replay_loader=FakeBuffer(),
                         heldout_quadrant=3, test_buffer_steps=32, num_inference_samples=64, probe=stub_probe,
                         privileged_context=True)
    assert df["return"].notna().all() and df["fb_offdiag"].notna().all() and df["fb_offdiag_train"].notna().all()
