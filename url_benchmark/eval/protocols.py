# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
"""Agent / env protocols used by the evaluation code, and the FB adapter.

The evaluation never touches FB internals directly: it goes through ``ZeroShotAgent``,
so a new FB variant only needs to keep the FBDDPGAgent hooks (or provide its own adapter).
"""
import contextlib
import io
import math
import typing as tp

import numpy as np
import torch
import torch.nn.functional as F

try:
    from typing import Protocol  # py>=3.8
except ImportError:  # pragma: no cover
    Protocol = object  # type: ignore


ArrayLike = tp.Union[np.ndarray, torch.Tensor]


class ZeroShotAgent(Protocol):
    """What the evaluator needs from an agent."""
    z_dim: int
    uses_context: bool

    def infer_z(self, goal: ArrayLike, reward: ArrayLike, context: tp.Optional[ArrayLike] = None) -> np.ndarray: ...

    def goal_z(self, goal: ArrayLike, context: tp.Optional[ArrayLike] = None) -> np.ndarray: ...

    def act(self, obs: np.ndarray, z: np.ndarray, context: tp.Optional[np.ndarray] = None) -> np.ndarray: ...

    def q(self, obs: ArrayLike, action: ArrayLike, z: ArrayLike, context: tp.Optional[ArrayLike] = None) -> np.ndarray: ...

    def B(self, goal: ArrayLike, context: tp.Optional[ArrayLike] = None) -> torch.Tensor: ...

    def sample_z(self, n: int) -> np.ndarray: ...


class ContextEnv(Protocol):
    """Env with dm_env-like TimeSteps; ``set_context`` is optional (no-op for non-contextual envs)."""

    def reset(self) -> tp.Any: ...

    def step(self, action: np.ndarray) -> tp.Any: ...

    def set_context(self, ctx: tp.Any) -> None: ...


class FBAdapter:
    """Wraps an ``FBDDPGAgent`` (or subclass) into the ZeroShotAgent protocol.

    Parameters
    ----------
    agent: FBDDPGAgent instance
    privileged_context: if True and the agent ``uses_context``, the true wind context is passed
        to the agent (oracle-context evaluation). Default False: context is withheld, which is the
        zero-shot setting under study.
    act_step: step passed to ``agent.act`` (only affects the exploration noise schedule, unused in eval mode)
    """

    def __init__(self, agent: tp.Any, privileged_context: bool = False, act_step: int = 10 ** 9) -> None:
        self.agent = agent
        self.privileged_context = privileged_context
        self.act_step = act_step

    # # # properties # # #

    @property
    def device(self) -> str:
        return self.agent.cfg.device

    @property
    def z_dim(self) -> int:
        return int(self.agent.cfg.z_dim)

    @property
    def uses_context(self) -> bool:
        return bool(getattr(self.agent, "uses_context", False))

    @property
    def goal_space(self) -> tp.Optional[str]:
        return getattr(self.agent.cfg, "goal_space", None)

    @property
    def name(self) -> str:
        return str(getattr(self.agent.cfg, "name", type(self.agent).__name__))

    def _ctx_kwargs(self, context: tp.Any) -> tp.Dict[str, tp.Any]:
        if self.uses_context and self.privileged_context and context is not None:
            return {"context": context}
        return {}

    def _t(self, x: ArrayLike) -> torch.Tensor:
        if isinstance(x, torch.Tensor):
            return x.to(self.device, dtype=torch.float32)
        return torch.as_tensor(np.asarray(x), device=self.device, dtype=torch.float32)

    def _encode(self, obs: torch.Tensor) -> torch.Tensor:
        enc = getattr(self.agent, "encoder", None)
        return enc(obs) if enc is not None else obs

    # # # protocol # # #

    @torch.no_grad()
    def B(self, goal: ArrayLike, context: tp.Optional[ArrayLike] = None) -> torch.Tensor:
        goal_t = self._t(goal)
        kw = self._ctx_kwargs(context)
        if hasattr(self.agent, "backward_repr"):
            ctx = self._t(kw["context"]) if kw else None
            return self.agent.backward_repr(goal_t, ctx=ctx)
        return self.agent.backward_net(goal_t)

    @torch.no_grad()
    def forward(self, obs: ArrayLike, action: ArrayLike, z: ArrayLike,
                context: tp.Optional[ArrayLike] = None, target: bool = False) -> tp.Tuple[torch.Tensor, torch.Tensor]:
        obs_t = self._encode(self._t(obs))
        action_t, z_t = self._t(action), self._t(z)
        if z_t.ndim == 1:
            z_t = z_t.unsqueeze(0).expand(obs_t.shape[0], -1)
        kw = self._ctx_kwargs(context)
        if hasattr(self.agent, "forward_repr"):
            ctx = self._t(kw["context"]) if kw else None
            return self.agent.forward_repr(obs_t, z_t, action_t, ctx=ctx, target=target)
        net = self.agent.forward_target_net if target else self.agent.forward_net
        return net(obs_t, z_t, action_t)

    @torch.no_grad()
    def q(self, obs: ArrayLike, action: ArrayLike, z: ArrayLike, context: tp.Optional[ArrayLike] = None) -> np.ndarray:
        """Q(s, a, z) = min_i F_i(s, a, z)^T z, shape (N,)."""
        F1, F2 = self.forward(obs, action, z, context)
        z_t = self._t(z)
        if z_t.ndim == 1:
            z_t = z_t.unsqueeze(0).expand(F1.shape[0], -1)
        q1, q2 = [(Fi * z_t).sum(-1) for Fi in (F1, F2)]
        return torch.min(q1, q2).cpu().numpy()

    @torch.no_grad()
    def infer_z(self, goal: ArrayLike, reward: ArrayLike, context: tp.Optional[ArrayLike] = None) -> np.ndarray:
        """z from labelled samples, via the agent's own inference (variants may override it)."""
        goal_t = self._t(goal)
        reward_t = self._t(reward).reshape(-1, 1)
        with contextlib.redirect_stdout(io.StringIO()):  # FBDDPGAgent prints reward statistics
            meta = self.agent.infer_meta_from_obs_and_rewards(goal_t, reward_t, **self._ctx_kwargs(context))
        return np.asarray(meta["z"], dtype=np.float32).reshape(-1)

    @torch.no_grad()
    def raw_z_norm(self, goal: ArrayLike, reward: ArrayLike, context: tp.Optional[ArrayLike] = None) -> float:
        """||E[r B]|| before the sqrt(d) normalization: rescales F.z into reward units."""
        B = self.B(goal, context)
        r = self._t(reward).reshape(-1, 1)
        return float(torch.norm(torch.matmul(r.T, B) / r.shape[0]).item())

    @torch.no_grad()
    def goal_z(self, goal: ArrayLike, context: tp.Optional[ArrayLike] = None) -> np.ndarray:
        goal_np = np.asarray(goal, dtype=np.float32)
        kw = self._ctx_kwargs(context)
        meta = self.agent.get_goal_meta(goal_np, **kw) if kw else self.agent.get_goal_meta(goal_np)
        return np.asarray(meta["z"], dtype=np.float32).reshape(-1)

    @torch.no_grad()
    def act(self, obs: np.ndarray, z: np.ndarray, context: tp.Optional[np.ndarray] = None) -> np.ndarray:
        meta = {"z": np.asarray(z, dtype=np.float32)}
        return self.agent.act(np.asarray(obs, dtype=np.float32), meta, self.act_step, eval_mode=True,
                              **self._ctx_kwargs(context))

    def sample_z(self, n: int) -> np.ndarray:
        return self.agent.sample_z(n).cpu().numpy()

    def project_z(self, z: np.ndarray) -> np.ndarray:
        """Projects onto the sphere of radius sqrt(z_dim) when the agent normalizes z."""
        z = np.asarray(z, dtype=np.float32)
        if getattr(self.agent.cfg, "norm_z", True):
            zt = torch.as_tensor(z).reshape(-1, self.z_dim)
            zt = math.sqrt(self.z_dim) * F.normalize(zt, dim=1)
            z = zt.numpy().reshape(z.shape)
        return z
