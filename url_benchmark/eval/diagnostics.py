# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
"""Failure-mode diagnostics for FB under dynamics shift.

| diagnostic            | what it localizes                                                        |
|-----------------------|--------------------------------------------------------------------------|
| q_mc_error            | F mis-estimates the successor measure under the test dynamics             |
| fb_loss_eval          | Bellman inconsistency of M = F^T B on held-out-wind transitions           |
| orthonormality        | B poorly conditioned on test states -> ill-posed z = E[r B]               |
| embedding_shift       | representation (B) shift between wind distributions                     |
| behavior_metrics      | policy drift: heading error, downwind drift, falls                       |
| z_alignment           | z inferred from training winds vs from test-wind data                    |
"""
import math
import typing as tp

import numpy as np
import torch

from .rollout import EpisodeRecord


def _unwrap(agent: tp.Any) -> tp.Any:
    return getattr(agent, "agent", agent)


def _t(x: tp.Any, device: str) -> torch.Tensor:
    if isinstance(x, torch.Tensor):
        return x.to(device, dtype=torch.float32)
    return torch.as_tensor(np.asarray(x), device=device, dtype=torch.float32)


# # # Q vs Monte-Carlo # # #

def q_mc_error(records: tp.Sequence[EpisodeRecord], gamma: float, z_scale: tp.Optional[float] = None,
               trim: bool = True) -> tp.Dict[str, float]:
    """Compares Q-hat(s_t, a_t) = F^T z with the Monte-Carlo discounted return G_t.

    With norm_z, z = sqrt(d) * E[rB] / ||E[rB]||, so F^T z is in reward units only up to the factor
    z_scale = ||E[rB]|| / sqrt(d); pass it when known. Scale-free metrics (corr, fitted-scale MAE)
    are reported regardless. trim drops the last ceil(1/(1-gamma)) steps of each episode whose
    G_t is truncated by the time limit.
    """
    qs, gs = [], []
    horizon = int(math.ceil(1.0 / (1.0 - gamma))) if gamma < 1 else 0
    for rec in records:
        q, g = np.asarray(rec.q_hat, np.float64), np.asarray(rec.disc_returns, np.float64)
        if trim and len(g) > 2 * horizon:
            q, g = q[:len(g) - horizon], g[:len(g) - horizon]
        qs.append(q)
        gs.append(g)
    q = np.concatenate(qs) if qs else np.zeros(0)
    g = np.concatenate(gs) if gs else np.zeros(0)
    ok = np.isfinite(q) & np.isfinite(g)
    q, g = q[ok], g[ok]
    nan = float("nan")
    if not q.size:
        return dict(q_mc_bias=nan, q_mc_mae=nan, q_mc_relmae=nan, q_mc_corr=nan, q_mc_scale=nan,
                    q_mc_relmae_scaled=nan)
    if z_scale is not None and np.isfinite(z_scale):
        q = q * z_scale
    denom = np.mean(np.abs(g)) + 1e-8
    alpha = float(np.dot(q, g) / (np.dot(q, q) + 1e-12))
    corr = float(np.corrcoef(q, g)[0, 1]) if q.std() > 1e-12 and g.std() > 1e-12 else nan
    return dict(
        q_mc_bias=float(np.mean(q - g)),
        q_mc_mae=float(np.mean(np.abs(q - g))),
        q_mc_relmae=float(np.mean(np.abs(q - g)) / denom),
        q_mc_corr=corr,
        q_mc_scale=alpha,
        q_mc_relmae_scaled=float(np.mean(np.abs(alpha * q - g)) / denom),
    )


# # # FB losses without optimization # # #

@torch.no_grad()
def fb_loss_eval(
    agent: tp.Any,
    obs: tp.Any,
    action: tp.Any,
    discount: tp.Any,
    next_obs: tp.Any,
    next_goal: tp.Any = None,
    z: tp.Any = None,
    step: int = 10 ** 9,
    context: tp.Any = None,
    next_context: tp.Any = None,
) -> tp.Dict[str, float]:
    """Recomputes the FB measure loss and the orthonormality loss of FBDDPGAgent.update_fb
    on a given batch, without gradients nor optimizer step (parameters are left untouched).

    Random calls happen in the same order as in update_fb (actor sample for the target), so with the
    same torch seed, batch and z the values equal update_fb's metrics. z defaults to the agent's prior.
    context / next_context: wind contexts of obs / next_obs, for agents taking the context as input
    (context_fb); next_context defaults to context (the wind is constant within an episode).
    """
    from url_benchmark import utils  # pylint: disable=import-outside-toplevel
    a = _unwrap(agent)
    cfg, dev = a.cfg, a.cfg.device
    encoder = getattr(a, "encoder", None)
    obs_t, next_obs_t = _t(obs, dev), _t(next_obs, dev)
    if encoder is not None:
        obs_t, next_obs_t = encoder(obs_t), encoder(next_obs_t)
    action_t = _t(action, dev)
    disc = _t(discount, dev).reshape(-1, 1)
    goal_t = next_obs_t if next_goal is None else _t(next_goal, dev)
    n = obs_t.shape[0]
    z_t = a.sample_z(n, device=dev) if z is None else _t(z, dev)
    if z_t.ndim == 1:
        z_t = z_t.unsqueeze(0).expand(n, -1)

    ctx_t = None if context is None else _t(context, dev)
    next_ctx_t = ctx_t if next_context is None else _t(next_context, dev)
    if hasattr(a, "actor_dist"):  # FBDDPGAgent hooks (handle the context of context-aware variants)
        dist = a.actor_dist(next_obs_t, z_t, step, ctx=next_ctx_t)
        next_action = dist.sample() if cfg.boltzmann else dist.sample(clip=cfg.stddev_clip)
        target_F1, target_F2 = a.forward_repr(next_obs_t, z_t, next_action, ctx=next_ctx_t, target=True)
        target_B = a.backward_repr(goal_t, ctx=next_ctx_t, target=True)
    else:
        if cfg.boltzmann:
            dist = a.actor(next_obs_t, z_t)
            next_action = dist.sample()
        else:
            stddev = utils.schedule(cfg.stddev_schedule, step)
            dist = a.actor(next_obs_t, z_t, stddev)
            next_action = dist.sample(clip=cfg.stddev_clip)
        target_F1, target_F2 = a.forward_target_net(next_obs_t, z_t, next_action)
        target_B = a.backward_target_net(goal_t)
    target_M = torch.min(torch.einsum('sd, td -> st', target_F1, target_B),
                         torch.einsum('sd, td -> st', target_F2, target_B))
    if hasattr(a, "forward_repr"):
        F1, F2 = a.forward_repr(obs_t, z_t, action_t, ctx=ctx_t)
        B = a.backward_repr(goal_t, ctx=next_ctx_t)
    else:
        F1, F2 = a.forward_net(obs_t, z_t, action_t)
        B = a.backward_net(goal_t)
    M1 = torch.einsum('sd, td -> st', F1, B)
    M2 = torch.einsum('sd, td -> st', F2, B)
    fb_offdiag = 0.5 * sum(utils.off_diagonal(M - disc * target_M).pow(2).mean() for M in [M1, M2])
    fb_diag = -sum(M.diag().mean() for M in [M1, M2])
    Cov = torch.matmul(B, B.T)
    orth_loss_diag = -2 * Cov.diag().mean()
    orth_loss_offdiag = utils.off_diagonal(Cov).pow(2).mean()
    out = dict(
        fb_offdiag=float(fb_offdiag), fb_diag=float(fb_diag), fb_measure_loss=float(fb_offdiag + fb_diag),
        orth_loss=float(orth_loss_offdiag + orth_loss_diag), orth_loss_diag=float(orth_loss_diag),
        orth_loss_offdiag=float(orth_loss_offdiag),
        M_diag=float(M1.diag().mean()), M_offdiag=float(utils.off_diagonal(M1).mean()),
    )
    out.update(orthonormality(B))
    return out


# # # B geometry # # #

def _np(x: tp.Any) -> np.ndarray:
    if isinstance(x, torch.Tensor):
        return x.detach().cpu().numpy().astype(np.float64)
    return np.asarray(x, dtype=np.float64)


def orthonormality(B: tp.Any) -> tp.Dict[str, float]:
    """How far E[B B^T] (as a d x d covariance B^T B / N) is from identity, and its conditioning."""
    b = _np(B)
    cov = b.T @ b / b.shape[0]
    eye_diff = cov - np.eye(cov.shape[0])
    eig = np.linalg.eigvalsh(cov)
    return dict(orth_l2=float(np.linalg.norm(eye_diff) / math.sqrt(cov.shape[0])),
                orth_linf=float(np.abs(eye_diff).max()),
                cov_cond=float(eig.max() / max(eig.min(), 1e-12)),
                cov_min_eig=float(eig.min()))


def linear_cka(X: tp.Any, Y: tp.Any) -> float:
    """Linear CKA between two representations of the SAME inputs (rows paired)."""
    x, y = _np(X), _np(Y)
    if x.shape[0] != y.shape[0]:
        raise ValueError("linear_cka requires paired samples (same number of rows)")
    x = x - x.mean(0)
    y = y - y.mean(0)
    hsic = np.linalg.norm(x.T @ y) ** 2
    return float(hsic / (np.linalg.norm(x.T @ x) * np.linalg.norm(y.T @ y) + 1e-12))


def _sqdist(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return np.maximum((a ** 2).sum(1)[:, None] + (b ** 2).sum(1)[None, :] - 2 * a @ b.T, 0.0)


def rbf_mmd(X: tp.Any, Y: tp.Any, bandwidth: tp.Optional[float] = None, max_samples: int = 2000,
            seed: int = 0) -> float:
    """Biased MMD^2 estimate with an RBF kernel (median heuristic bandwidth on pooled samples)."""
    rng = np.random.RandomState(seed)
    x, y = _np(X), _np(Y)
    if len(x) > max_samples:
        x = x[rng.choice(len(x), max_samples, replace=False)]
    if len(y) > max_samples:
        y = y[rng.choice(len(y), max_samples, replace=False)]
    if bandwidth is None:
        pooled = np.concatenate([x, y])
        d = _sqdist(pooled, pooled)
        med = np.median(d[np.triu_indices_from(d, k=1)]) if len(pooled) > 1 else 1.0
        bandwidth = math.sqrt(max(med, 1e-12) / 2.0)
    gamma = 1.0 / (2 * bandwidth ** 2)
    kxx = np.exp(-gamma * _sqdist(x, x)).mean()
    kyy = np.exp(-gamma * _sqdist(y, y)).mean()
    kxy = np.exp(-gamma * _sqdist(x, y)).mean()
    return float(max(kxx + kyy - 2 * kxy, 0.0))


def embedding_shift(B_ref: tp.Any, B_test: tp.Any, paired: bool = False) -> tp.Dict[str, float]:
    """Distribution shift of B embeddings between a reference (training winds) and a test set.

    mmd: RBF MMD^2; mean_shift: ||mu_test - mu_ref|| / E||B_ref||; cov_shift: relative Frobenius
    change of the covariance; mahalanobis_ratio: mean Mahalanobis distance of test points to the
    reference Gaussian, divided by that of reference points (1 = no covariate shift).
    cka is only defined for paired rows (same inputs, two models)."""
    r, t = _np(B_ref), _np(B_test)
    mu_r, mu_t = r.mean(0), t.mean(0)
    cr, ct = np.cov(r.T), np.cov(t.T)
    prec = np.linalg.pinv(cr + 1e-6 * np.eye(cr.shape[0]))

    def maha(x: np.ndarray) -> float:
        dx = x - mu_r
        return float(np.sqrt(np.maximum(np.einsum("nd,de,ne->n", dx, prec, dx), 0)).mean())
    out = dict(
        b_mmd=rbf_mmd(r, t),
        b_mean_shift=float(np.linalg.norm(mu_t - mu_r) / (np.linalg.norm(r, axis=1).mean() + 1e-12)),
        b_cov_shift=float(np.linalg.norm(ct - cr) / (np.linalg.norm(cr) + 1e-12)),
        b_mahalanobis_ratio=float(maha(t) / (maha(r) + 1e-12)),
    )
    if paired:
        out["b_cka"] = linear_cka(r, t)
    return out


def z_alignment(z_a: tp.Any, z_b: tp.Any) -> float:
    a, b = _np(z_a).reshape(-1), _np(z_b).reshape(-1)
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))


# # # behavior # # #

def _angle_diff_deg(a: float, b: float) -> float:
    return float(abs((a - b + 180.0) % 360.0 - 180.0))


def behavior_metrics(record: EpisodeRecord, task_direction_deg: tp.Optional[float] = None) -> tp.Dict[str, float]:
    """heading_err: angle between mean world velocity and the task direction (deg);
    progress_v: mean velocity along the task direction; drift_v: mean velocity along the wind;
    displacement: final distance from start; upright_frac: fraction of steps with torso upright > 0."""
    nan = float("nan")
    vel = np.asarray(record.velocity, np.float64)
    mean_v = np.nanmean(vel, axis=0) if len(vel) else np.full(2, np.nan)
    out = dict(heading_err=nan, progress_v=nan, drift_v=nan, displacement=nan, upright_frac=nan)
    if np.all(np.isfinite(mean_v)):
        if task_direction_deg is not None:
            th = np.deg2rad(task_direction_deg)
            u = np.array([np.cos(th), np.sin(th)])
            out["progress_v"] = float(mean_v @ u)
            if np.linalg.norm(mean_v) > 1e-8:
                out["heading_err"] = _angle_diff_deg(float(np.rad2deg(np.arctan2(mean_v[1], mean_v[0]))),
                                                     task_direction_deg)
        w = np.asarray(record.wind, np.float64)
        if np.all(np.isfinite(w)) and np.linalg.norm(w[:2]) > 1e-8:
            out["drift_v"] = float(mean_v @ (w[:2] / np.linalg.norm(w[:2])))
    xy = np.asarray(record.xy, np.float64)
    if len(xy) and np.all(np.isfinite(xy[[0, -1]])):
        out["displacement"] = float(np.linalg.norm(xy[-1] - xy[0]))
    up = np.asarray(record.upright, np.float64)
    if up.size and np.all(np.isfinite(up)):
        out["upright_frac"] = float(np.mean(up > 0))
    return out
