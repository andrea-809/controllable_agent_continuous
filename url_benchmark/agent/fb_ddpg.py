# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

# pylint: disable=unused-import
import pdb
import copy
import math
import logging
import dataclasses
from collections import OrderedDict
import typing as tp

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from hydra.core.config_store import ConfigStore
import omegaconf
from dm_env import specs

from url_benchmark import utils
# from url_benchmark import replay_buffer as rb
from url_benchmark.in_memory_replay_buffer import ReplayBuffer
from url_benchmark.dmc import TimeStep
from url_benchmark import goals as _goals
from .ddpg import MetaDict
from .fb_modules import IdentityMap
from .ddpg import Encoder
from .fb_modules import Actor, DiagGaussianActor, ForwardMap, BackwardMap, OnlineCov


logger = logging.getLogger(__name__)


@dataclasses.dataclass
class FBDDPGAgentConfig:
    # @package agent
    _target_: str = "url_benchmark.agent.fb_ddpg.FBDDPGAgent"
    name: str = "fb_ddpg"
    # reward_free: ${reward_free}
    obs_type: str = omegaconf.MISSING  # to be specified later
    obs_shape: tp.Tuple[int, ...] = omegaconf.MISSING  # to be specified later
    action_shape: tp.Tuple[int, ...] = omegaconf.MISSING  # to be specified later
    device: str = omegaconf.II("device")  # ${device}
    lr: float = 1e-4
    lr_coef: float = 1
    fb_target_tau: float = 0.01  # 0.001-0.01
    update_every_steps: int = 2
    use_tb: bool = omegaconf.II("use_tb")  # ${use_tb}
    use_wandb: bool = omegaconf.II("use_wandb")  # ${use_wandb}
    use_hiplog: bool = omegaconf.II("use_hiplog")  # ${use_wandb}
    num_expl_steps: int = omegaconf.MISSING  # ???  # to be specified later
    num_inference_steps: int = 5120
    hidden_dim: int = 1024   # 128, 2048
    backward_hidden_dim: int = 526   # 512
    feature_dim: int = 512   # 128, 1024
    z_dim: int = 50  # 100
    stddev_schedule: str = "0.2"  # "linear(1,0.2,200000)" #
    stddev_clip: float = 0.3  # 1
    update_z_every_step: int = 300
    update_z_proba: float = 1.0
    nstep: int = 1
    batch_size: int = 1024  # 512
    init_fb: bool = True
    update_encoder: bool = omegaconf.II("update_encoder")  # ${update_encoder}
    goal_space: tp.Optional[str] = omegaconf.II("goal_space")
    ortho_coef: float = 1.0  # 0.01-10
    log_std_bounds: tp.Tuple[float, float] = (-5, 2)  # param for DiagGaussianActor
    temp: float = 1  # temperature for DiagGaussianActor
    boltzmann: bool = False  # set to true for DiagGaussianActor
    debug: bool = False
    future_ratio: float = 0.0
    mix_ratio: float = 0.5  # 0-1
    rand_weight: bool = False  # True, False
    preprocess: bool = True
    norm_z: bool = True
    q_loss: bool = False
    q_loss_coef: float = 0.01
    additional_metric: bool = False
    add_trunk: bool = False


cs = ConfigStore.instance()
cs.store(group="agent", name="fb_ddpg", node=FBDDPGAgentConfig)


OptTensor = tp.Optional[torch.Tensor]


@dataclasses.dataclass
class FBBatch:
    """Agent-internal view of a replay batch, built once per update by `prepare_batch`.

    Context fields (`ctx`, `next_ctx`, `future_ctx`) hold per-transition environment
    parameters (eg: wind) when the replay buffer provides them, else None.
    `ctx` is aligned with `obs` and `backward_input`, `next_ctx` with `next_obs`/`next_goal`,
    `future_ctx` with `future_goal`. Classic FB ignores all of them.
    """
    obs: torch.Tensor
    action: torch.Tensor
    discount: torch.Tensor
    next_obs: torch.Tensor
    next_goal: torch.Tensor
    reward: OptTensor = None
    backward_input: OptTensor = None
    future_goal: OptTensor = None
    ctx: OptTensor = None
    next_ctx: OptTensor = None
    future_ctx: OptTensor = None


def _select(x: OptTensor, idx: tp.Any) -> OptTensor:
    return None if x is None else x[idx]


class FBDDPGAgent:
    """Forward-Backward agent with DDPG-style actor.

    Extension points for FB variants (subclass, override, then register a config with
    `cs.store(group="agent", name=<name>, node=<Config>)` and import the module in agent/__init__.py):
    - network builders: `_make_actor`, `_make_forward`, `_make_backward` and the input dims
      `_actor_input_dim`, `_forward_input_dim`, `_backward_input_dim`; `_fb_param_groups`
    - representation hooks: `forward_repr`, `backward_repr`, `actor_dist` (all accept an optional ctx)
    - training pipeline: `prepare_batch`, `sample_train_z`, `fb_loss`, `ortho_loss`, `actor_loss`
    - task inference: `infer_z`
    Set `uses_context = True` to receive the environment context in `act`
    and in z inference from the workspace.
    """

    config_class: tp.ClassVar[tp.Type[tp.Any]] = FBDDPGAgentConfig
    uses_context: tp.ClassVar[bool] = False

    # pylint: disable=unused-argument
    def __init__(self,
                 **kwargs: tp.Any
                 ):
        cfg = self.config_class(**kwargs)
        self.cfg = cfg
        assert len(cfg.action_shape) == 1
        self.action_dim = cfg.action_shape[0]
        self.solved_meta: tp.Any = None

        # models
        if cfg.obs_type == 'pixels':
            self.aug: nn.Module = utils.RandomShiftsAug(pad=4)
            self.encoder: nn.Module = Encoder(cfg.obs_shape).to(cfg.device)
            self.obs_dim = self.encoder.repr_dim
        else:
            self.aug = nn.Identity()
            self.encoder = nn.Identity()
            self.obs_dim = cfg.obs_shape[0]
        if cfg.feature_dim < self.obs_dim:
            logger.warning(f"feature_dim {cfg.feature_dim} should not be smaller that obs_dim {self.obs_dim}")
        goal_dim = self.obs_dim
        if cfg.goal_space is not None:
            goal_dim = _goals.get_goal_space_dim(cfg.goal_space)
        self.goal_dim = goal_dim
        if cfg.z_dim < goal_dim:
            logger.warning(f"z_dim {cfg.z_dim} should not be smaller that goal_dim {goal_dim}")
        self._build_networks()
        self._build_optimizers()

        self.train()
        self.forward_target_net.train()
        self.backward_target_net.train()
        self.actor_success: tp.List[float] = []  # only for debugging, can be removed eventually

    # # # network builders (creation order matters for RNG reproducibility) # # #

    def _actor_input_dim(self) -> int:
        return self.obs_dim

    def _forward_input_dim(self) -> int:
        return self.obs_dim

    def _backward_input_dim(self) -> int:
        return self.goal_dim

    def _make_actor(self) -> nn.Module:
        cfg = self.cfg
        if cfg.boltzmann:
            return DiagGaussianActor(self._actor_input_dim(), cfg.z_dim, self.action_dim,
                                     cfg.hidden_dim, cfg.log_std_bounds).to(cfg.device)
        return Actor(self._actor_input_dim(), cfg.z_dim, self.action_dim,
                     cfg.feature_dim, cfg.hidden_dim,
                     preprocess=cfg.preprocess, add_trunk=cfg.add_trunk).to(cfg.device)

    def _make_forward(self) -> nn.Module:
        cfg = self.cfg
        return ForwardMap(self._forward_input_dim(), cfg.z_dim, self.action_dim,
                          cfg.feature_dim, cfg.hidden_dim,
                          preprocess=cfg.preprocess, add_trunk=cfg.add_trunk).to(cfg.device)

    def _make_backward(self) -> nn.Module:
        cfg = self.cfg
        if cfg.debug:
            return IdentityMap().to(cfg.device)
        return BackwardMap(self._backward_input_dim(), cfg.z_dim, cfg.backward_hidden_dim,
                           norm_z=cfg.norm_z).to(cfg.device)

    def _build_networks(self) -> None:
        self.actor: nn.Module = self._make_actor()
        self.forward_net: nn.Module = self._make_forward()
        self.backward_net: nn.Module = self._make_backward()
        self.backward_target_net: nn.Module = self._make_backward()
        # build up the target network
        self.forward_target_net: nn.Module = self._make_forward()
        # load the weights into the target networks
        self.forward_target_net.load_state_dict(self.forward_net.state_dict())
        self.backward_target_net.load_state_dict(self.backward_net.state_dict())

    def _fb_param_groups(self) -> tp.List[tp.Dict[str, tp.Any]]:
        return [{'params': self.forward_net.parameters()},
                {'params': self.backward_net.parameters(), 'lr': self.cfg.lr_coef * self.cfg.lr}]

    def _build_optimizers(self) -> None:
        cfg = self.cfg
        self.encoder_opt: tp.Optional[torch.optim.Adam] = None
        if cfg.obs_type == 'pixels':
            self.encoder_opt = torch.optim.Adam(self.encoder.parameters(), lr=cfg.lr)
        self.actor_opt = torch.optim.Adam(self.actor.parameters(), lr=cfg.lr)
        self.fb_opt = torch.optim.Adam(self._fb_param_groups(), lr=cfg.lr)  # type: ignore

    def train(self, training: bool = True) -> None:
        self.training = training
        for net in [self.encoder, self.actor, self.forward_net, self.backward_net]:
            net.train(training)

    def init_from(self, other) -> None:
        # copy parameters over
        names = ["encoder", "actor"]
        if self.cfg.init_fb:
            names += ["forward_net", "backward_net", "backward_target_net", "forward_target_net"]
        for name in names:
            utils.hard_update_params(getattr(other, name), getattr(self, name))
        for key, val in self.__dict__.items():
            if isinstance(val, torch.optim.Optimizer):
                val.load_state_dict(copy.deepcopy(getattr(other, key).state_dict()))

    # # # representation hooks (ctx is ignored by classic FB) # # #

    def forward_repr(self, obs: torch.Tensor, z: torch.Tensor, action: torch.Tensor,
                     ctx: OptTensor = None, target: bool = False) -> tp.Tuple[torch.Tensor, torch.Tensor]:
        """Returns the two forward heads F1(s, a, z), F2(s, a, z), each batch x z_dim"""
        net = self.forward_target_net if target else self.forward_net
        return net(obs, z, action)

    def backward_repr(self, goal: torch.Tensor, ctx: OptTensor = None, target: bool = False) -> torch.Tensor:
        """Returns B(goal), batch x z_dim"""
        net = self.backward_target_net if target else self.backward_net
        return net(goal)

    def actor_dist(self, obs: torch.Tensor, z: torch.Tensor, step: int, ctx: OptTensor = None) -> tp.Any:
        """Returns the policy distribution pi(.|s, z)"""
        if self.cfg.boltzmann:
            return self.actor(obs, z)
        stddev = utils.schedule(self.cfg.stddev_schedule, step)
        return self.actor(obs, z, stddev)

    def _project_z(self, z: torch.Tensor) -> torch.Tensor:
        if self.cfg.norm_z:
            z = math.sqrt(self.cfg.z_dim) * F.normalize(z, dim=1)
        return z

    def _context_tensor(self, context: tp.Any) -> OptTensor:
        """Converts an optional context (numpy or torch, with or without batch dim) to a 2D tensor"""
        if context is None:
            return None
        ctx = torch.as_tensor(context, device=self.cfg.device, dtype=torch.float32)
        return ctx.unsqueeze(0) if ctx.dim() == 1 else ctx

    # # # task inference # # #

    def infer_z(self, goal: torch.Tensor, reward: torch.Tensor, ctx: OptTensor = None) -> torch.Tensor:
        """z = E[r(s) B(s)] estimated on samples, projected on the sphere if norm_z (1 x z_dim)"""
        with torch.no_grad():
            B = self.backward_repr(goal, ctx=ctx)
        z = torch.matmul(reward.T, B) / reward.shape[0]
        return self._project_z(z)

    def get_goal_meta(self, goal_array: np.ndarray, context: tp.Any = None) -> MetaDict:
        desired_goal = torch.tensor(goal_array).unsqueeze(0).to(self.cfg.device)
        with torch.no_grad():
            z = self.backward_repr(desired_goal, ctx=self._context_tensor(context))
        z = self._project_z(z)
        z = z.squeeze(0).cpu().numpy()
        meta = OrderedDict()
        meta['z'] = z
        return meta

    def infer_meta(self, replay_loader: ReplayBuffer) -> MetaDict:
        obs_list, reward_list, ctx_list = [], [], []
        batch_size = 0
        while batch_size < self.cfg.num_inference_steps:
            batch = replay_loader.sample(self.cfg.batch_size)
            batch = batch.to(self.cfg.device)
            obs_list.append(batch.next_goal if self.cfg.goal_space is not None else batch.next_obs)
            reward_list.append(batch.reward)
            ctx_list.append(self.prepare_batch(batch).next_ctx)
            batch_size += batch.next_obs.size(0)
        obs, reward = torch.cat(obs_list, 0), torch.cat(reward_list, 0)  # type: ignore
        obs, reward = obs[:self.cfg.num_inference_steps], reward[:self.cfg.num_inference_steps]
        context: OptTensor = None
        if all(c is not None for c in ctx_list):
            context = torch.cat(ctx_list, 0)[:self.cfg.num_inference_steps]  # type: ignore
        return self.infer_meta_from_obs_and_rewards(obs, reward, context=context)

    def infer_meta_from_obs_and_rewards(self, obs: torch.Tensor, reward: torch.Tensor,
                                        context: tp.Any = None) -> MetaDict:
        """Infers z from (next) observations/goals and their rewards.
        context, if provided, is aligned with obs (batch x context_dim)
        """
        logger.info(f"Inferring z from {reward.shape[0]} rewards: max={reward.max().item():.4g}, "
                    f"median={reward.median().item():.4g}, mean={reward.mean().item():.4g}, "
                    f"min={reward.min().item():.4g}")
        z = self.infer_z(obs, reward, ctx=self._context_tensor(context))
        meta = OrderedDict()
        meta['z'] = z.squeeze().cpu().numpy()
        return meta

    def sample_z(self, size, device: str = "cpu"):
        gaussian_rdv = torch.randn((size, self.cfg.z_dim), dtype=torch.float32, device=device)
        gaussian_rdv = F.normalize(gaussian_rdv, dim=1)
        if self.cfg.norm_z:
            z = math.sqrt(self.cfg.z_dim) * gaussian_rdv
        else:
            uniform_rdv = torch.rand((size, self.cfg.z_dim), dtype=torch.float32, device=device)
            z = np.sqrt(self.cfg.z_dim) * uniform_rdv * gaussian_rdv
        return z

    def init_meta(self) -> MetaDict:
        if self.solved_meta is not None:
            print('solved_meta')
            return self.solved_meta
        else:
            z = self.sample_z(1)
            z = z.squeeze().numpy()
            meta = OrderedDict()
            meta['z'] = z
        return meta

    # pylint: disable=unused-argument
    def update_meta(
        self,
        meta: MetaDict,
        global_step: int,
        time_step: TimeStep,
        finetune: bool = False,
        replay_loader: tp.Optional[ReplayBuffer] = None
    ) -> MetaDict:
        if global_step % self.cfg.update_z_every_step == 0 and np.random.rand() < self.cfg.update_z_proba:
            return self.init_meta()
        return meta

    def act(self, obs, meta, step, eval_mode, context: tp.Any = None) -> tp.Any:
        obs = torch.as_tensor(obs, device=self.cfg.device, dtype=torch.float32).unsqueeze(0)  # type: ignore
        h = self.encoder(obs)
        z = torch.as_tensor(meta['z'], device=self.cfg.device).unsqueeze(0)  # type: ignore
        ctx = self._context_tensor(context)
        dist = self.actor_dist(h, z, step, ctx=ctx)
        if eval_mode:
            action = dist.mean
            if self.cfg.additional_metric:
                # the following is doing extra computation only used for metrics,
                # it should be deactivated eventually
                F_mean_s = self.forward_repr(obs, z, action, ctx=ctx)
                # F_samp_s = self.forward_net(obs, z, dist.sample())
                F_rand_s = self.forward_repr(obs, z, torch.zeros_like(action).uniform_(-1.0, 1.0), ctx=ctx)
                Qs = [torch.min(*(torch.einsum('sd, sd -> s', F, z) for F in Fs)) for Fs in [F_mean_s, F_rand_s]]
                self.actor_success = (Qs[0] > Qs[1]).cpu().numpy().tolist()
        else:
            action = dist.sample()
            if step < self.cfg.num_expl_steps:
                action.uniform_(-1.0, 1.0)
        return action.cpu().numpy()[0]

    def compute_z_correl(self, time_step: TimeStep, meta: MetaDict) -> float:
        goal = time_step.goal if self.cfg.goal_space is not None else time_step.observation  # type: ignore
        ctx = self._context_tensor(getattr(time_step, "context", None)) if self.uses_context else None
        with torch.no_grad():
            zs = [torch.Tensor(x).unsqueeze(0).float().to(self.cfg.device) for x in [goal, meta["z"]]]
            zs[0] = self.backward_repr(zs[0], ctx=ctx)
            zs = [F.normalize(z, 1) for z in zs]
            return torch.matmul(zs[0], zs[1].T).item()

    # # # training pipeline # # #

    def prepare_batch(self, batch: tp.Any) -> FBBatch:
        """Builds the agent-internal batch from a replay EpisodeBatch (already on device)"""
        next_obs = next_goal = batch.next_obs
        backward_input = batch.obs
        future_goal = batch.future_obs
        if self.cfg.goal_space is not None:
            assert batch.next_goal is not None
            assert batch.goal is not None
            next_goal = batch.next_goal
            backward_input = batch.goal
            future_goal = batch.future_goal
        # context: dedicated EpisodeBatch fields if available, else legacy storage in meta
        ctx = getattr(batch, "context", None)
        if ctx is None:
            ctx = batch.meta.get("context", None)
        next_ctx = getattr(batch, "next_context", None)
        future_ctx = getattr(batch, "future_context", None)
        # context is constant within an episode by default, so fall back to the current one
        next_ctx = ctx if next_ctx is None else next_ctx
        future_ctx = ctx if future_ctx is None else future_ctx
        return FBBatch(obs=batch.obs, action=batch.action, discount=batch.discount, next_obs=next_obs,
                       next_goal=next_goal, reward=batch.reward, backward_input=backward_input,
                       future_goal=future_goal, ctx=ctx, next_ctx=next_ctx, future_ctx=future_ctx)

    def sample_train_z(self, fbb: FBBatch) -> torch.Tensor:
        """Samples the z used for training: random on the sphere, mixed with B(s) of
        random batch states (mix_ratio) and of future states (hindsight, future_ratio)
        """
        z = self.sample_z(self.cfg.batch_size, device=self.cfg.device)
        if not z.shape[-1] == self.cfg.z_dim:
            raise RuntimeError("There's something wrong with the logic here")
        assert fbb.backward_input is not None
        perm = torch.randperm(self.cfg.batch_size)
        backward_input = fbb.backward_input[perm]
        backward_ctx = _select(fbb.ctx, perm)

        if self.cfg.mix_ratio > 0:
            mix_idxs: tp.Any = np.where(np.random.uniform(size=self.cfg.batch_size) < self.cfg.mix_ratio)[0]
            if not self.cfg.rand_weight:
                with torch.no_grad():
                    mix_z = self.backward_repr(backward_input[mix_idxs], ctx=_select(backward_ctx, mix_idxs)).detach()
            else:
                # generate random weight
                weight = torch.rand(size=(mix_idxs.shape[0], self.cfg.batch_size)).to(self.cfg.device)
                weight = F.normalize(weight, dim=1)
                uniform_rdv = torch.rand(mix_idxs.shape[0], 1).to(self.cfg.device)
                weight = uniform_rdv * weight
                with torch.no_grad():
                    mix_z = torch.matmul(weight, self.backward_repr(backward_input, ctx=backward_ctx).detach())
            mix_z = self._project_z(mix_z)
            z[mix_idxs] = mix_z

        # hindsight replay
        if self.cfg.future_ratio > 0:
            assert fbb.future_goal is not None
            future_idxs = np.where(np.random.uniform(size=self.cfg.batch_size) < self.cfg.future_ratio)
            z[future_idxs] = self.backward_repr(fbb.future_goal[future_idxs],
                                                ctx=_select(fbb.future_ctx, future_idxs)).detach()
        return z

    def fb_loss(self, fbb: FBBatch, z: torch.Tensor, step: int
                ) -> tp.Tuple[torch.Tensor, tp.Dict[str, torch.Tensor], torch.Tensor]:
        """Successor measure loss (+ optional Q loss).
        Returns the loss, intermediate tensors (for metrics) and B(next_goal) (for the ortho loss)
        """
        obs, action, discount, next_obs, next_goal = fbb.obs, fbb.action, fbb.discount, fbb.next_obs, fbb.next_goal
        info: tp.Dict[str, torch.Tensor] = {}
        # compute target successor measure
        with torch.no_grad():
            dist = self.actor_dist(next_obs, z, step, ctx=fbb.next_ctx)
            if self.cfg.boltzmann:
                next_action = dist.sample()
            else:
                next_action = dist.sample(clip=self.cfg.stddev_clip)
            target_F1, target_F2 = self.forward_repr(next_obs, z, next_action, ctx=fbb.next_ctx, target=True)
            target_B = self.backward_repr(next_goal, ctx=fbb.next_ctx, target=True)  # batch x z_dim
            target_M1 = torch.einsum('sd, td -> st', target_F1, target_B)  # batch x batch
            target_M2 = torch.einsum('sd, td -> st', target_F2, target_B)  # batch x batch
            target_M = torch.min(target_M1, target_M2)

        # compute FB loss
        F1, F2 = self.forward_repr(obs, z, action, ctx=fbb.ctx)
        B = self.backward_repr(next_goal, ctx=fbb.next_ctx)
        M1 = torch.einsum('sd, td -> st', F1, B)  # batch x batch
        M2 = torch.einsum('sd, td -> st', F2, B)  # batch x batch
        I = torch.eye(*M1.size(), device=M1.device)
        off_diag = ~I.bool()
        fb_offdiag: tp.Any = 0.5 * sum((M - discount * target_M)[off_diag].pow(2).mean() for M in [M1, M2])
        fb_diag: tp.Any = -sum(M.diag().mean() for M in [M1, M2])
        fb_loss = fb_offdiag + fb_diag
        info.update(target_M=target_M, M1=M1, F1=F1, fb_diag=fb_diag, fb_offdiag=fb_offdiag)

        # Q LOSS
        if self.cfg.q_loss:
            with torch.no_grad():
                next_Q1, nextQ2 = [torch.einsum('sd, sd -> s', target_Fi, z) for target_Fi in [target_F1, target_F2]]
                next_Q = torch.min(next_Q1, nextQ2)
                cov = torch.matmul(B.T, B) / B.shape[0]
                inv_cov = torch.inverse(cov)
                implicit_reward = (torch.matmul(B, inv_cov) * z).sum(dim=1)  # batch_size
                target_Q = implicit_reward.detach() + discount.squeeze(1) * next_Q  # batch_size
            Q1, Q2 = [torch.einsum('sd, sd -> s', Fi, z) for Fi in [F1, F2]]
            q_loss = F.mse_loss(Q1, target_Q) + F.mse_loss(Q2, target_Q)
            fb_loss += self.cfg.q_loss_coef * q_loss
            info["q_loss"] = q_loss
        return fb_loss, info, B

    def ortho_loss(self, B: torch.Tensor) -> tp.Tuple[torch.Tensor, tp.Dict[str, torch.Tensor]]:
        """Orthonormality loss for the backward embedding: E[B B^T] ~ I"""
        off_diag = ~torch.eye(B.shape[0], device=B.device).bool()
        Cov = torch.matmul(B, B.T)
        orth_loss_diag = - 2 * Cov.diag().mean()
        orth_loss_offdiag = Cov[off_diag].pow(2).mean()
        orth_loss = orth_loss_offdiag + orth_loss_diag
        return orth_loss, dict(orth_loss_diag=orth_loss_diag, orth_loss_offdiag=orth_loss_offdiag)

    def update_fb_batch(self, fbb: FBBatch, z: torch.Tensor, step: int) -> tp.Dict[str, float]:
        """One optimization step of F and B"""
        metrics: tp.Dict[str, float] = {}
        fb_loss, info, B = self.fb_loss(fbb, z, step)
        orth_loss, orth_info = self.ortho_loss(B)
        fb_loss += self.cfg.ortho_coef * orth_loss

        if self.cfg.use_tb or self.cfg.use_wandb or self.cfg.use_hiplog:
            metrics['target_M'] = info["target_M"].mean().item()
            metrics['M1'] = info["M1"].mean().item()
            metrics['F1'] = info["F1"].mean().item()
            metrics['B'] = B.mean().item()
            metrics['B_norm'] = torch.norm(B, dim=-1).mean().item()
            metrics['z_norm'] = torch.norm(z, dim=-1).mean().item()
            metrics['fb_loss'] = fb_loss.item()
            metrics['fb_diag'] = info["fb_diag"].item()
            metrics['fb_offdiag'] = info["fb_offdiag"].item()
            if "q_loss" in info:
                metrics['q_loss'] = info["q_loss"].item()
            metrics['orth_loss'] = orth_loss.item()
            metrics['orth_loss_diag'] = orth_info["orth_loss_diag"].item()
            metrics['orth_loss_offdiag'] = orth_info["orth_loss_offdiag"].item()
            eye_diff = torch.matmul(B.T, B) / B.shape[0] - torch.eye(B.shape[1], device=B.device)
            metrics['orth_linf'] = torch.max(torch.abs(eye_diff)).item()
            metrics['orth_l2'] = eye_diff.norm().item() / math.sqrt(B.shape[1])
            if isinstance(self.fb_opt, torch.optim.Adam):
                metrics["fb_opt_lr"] = self.fb_opt.param_groups[0]["lr"]

        # optimize FB
        if self.encoder_opt is not None:
            self.encoder_opt.zero_grad(set_to_none=True)
        self.fb_opt.zero_grad(set_to_none=True)
        fb_loss.backward()
        self.fb_opt.step()
        if self.encoder_opt is not None:
            self.encoder_opt.step()
        return metrics

    def update_fb(
        self,
        obs: torch.Tensor,
        action: torch.Tensor,
        discount: torch.Tensor,
        next_obs: torch.Tensor,
        next_goal: torch.Tensor,
        z: torch.Tensor,
        step: int,
        ctx: OptTensor = None,
        next_ctx: OptTensor = None,
    ) -> tp.Dict[str, float]:
        """Legacy signature, see update_fb_batch"""
        fbb = FBBatch(obs=obs, action=action, discount=discount, next_obs=next_obs, next_goal=next_goal,
                      ctx=ctx, next_ctx=ctx if next_ctx is None else next_ctx)
        return self.update_fb_batch(fbb, z, step)

    def actor_loss(self, obs: torch.Tensor, z: torch.Tensor, step: int, ctx: OptTensor = None
                   ) -> tp.Tuple[torch.Tensor, tp.Dict[str, torch.Tensor]]:
        """Maximizes Q(s, a, z) = min_i F_i(s, a, z)^T z (with entropy if boltzmann)"""
        dist = self.actor_dist(obs, z, step, ctx=ctx)
        if self.cfg.boltzmann:
            action = dist.rsample()
        else:
            action = dist.sample(clip=self.cfg.stddev_clip)

        log_prob = dist.log_prob(action).sum(-1, keepdim=True)
        F1, F2 = self.forward_repr(obs, z, action, ctx=ctx)
        Q1 = torch.einsum('sd, sd -> s', F1, z)
        Q2 = torch.einsum('sd, sd -> s', F2, z)
        info: tp.Dict[str, torch.Tensor] = dict(log_prob=log_prob)
        if self.cfg.additional_metric:
            info["q1_success"] = Q1 > Q2
        Q = torch.min(Q1, Q2)
        info["Q"] = Q
        actor_loss = (self.cfg.temp * log_prob - Q).mean() if self.cfg.boltzmann else -Q.mean()
        return actor_loss, info

    def update_actor(self, obs: torch.Tensor, z: torch.Tensor, step: int, ctx: OptTensor = None) -> tp.Dict[str, float]:
        metrics: tp.Dict[str, float] = {}
        actor_loss, info = self.actor_loss(obs, z, step, ctx=ctx)

        # optimize actor
        self.actor_opt.zero_grad(set_to_none=True)
        actor_loss.backward()
        self.actor_opt.step()

        if self.cfg.use_tb or self.cfg.use_wandb:
            metrics['actor_loss'] = actor_loss.item()
            metrics['q'] = info["Q"].mean().item()
            if "q1_success" in info:
                metrics['q1_success'] = info["q1_success"].float().mean().item()
            metrics['actor_logprob'] = info["log_prob"].mean().item()

        return metrics

    def aug_and_encode(self, obs: torch.Tensor) -> torch.Tensor:
        obs = self.aug(obs)
        return self.encoder(obs)

    def update(self, replay_loader: ReplayBuffer, step: int) -> tp.Dict[str, float]:
        metrics: tp.Dict[str, float] = {}

        if step % self.cfg.update_every_steps != 0:
            return metrics

        batch = replay_loader.sample(self.cfg.batch_size)
        batch = batch.to(self.cfg.device)
        fbb = self.prepare_batch(batch)
        z = self.sample_train_z(fbb)

        metrics.update(self.update_fb_batch(fbb, z, step))

        # update actor
        metrics.update(self.update_actor(fbb.obs, z, step, ctx=fbb.ctx))

        # update critic target
        utils.soft_update_params(self.forward_net, self.forward_target_net,
                                 self.cfg.fb_target_tau)
        utils.soft_update_params(self.backward_net, self.backward_target_net,
                                 self.cfg.fb_target_tau)
        return metrics

    # def update(self, replay_loader: tp.Iterator[rb.EpisodeBatch], step: int) -> tp.Dict[str, float]:
    #     metrics: tp.Dict[str, float] = {}
    #
    #     if step % self.cfg.update_every_steps != 0:
    #         return metrics
    #
    #     for _ in range(self.cfg.num_fb_updates):
    #         batch = next(replay_loader)
    #         batch = batch.to(self.cfg.device)
    #         if self.cfg.mix_ratio > 0:
    #             assert self.cfg.batch_size % 3 == 0
    #             mini_batch_size = self.cfg.batch_size // 3
    #         else:
    #             assert self.cfg.batch_size % 2 == 0
    #             mini_batch_size = self.cfg.batch_size // 2
    #         idxs = list(range(mini_batch_size))
    #         idxs_prime = list(range(mini_batch_size, 2 * mini_batch_size))
    #
    #         # pdb.set_trace()
    #         obs = batch.obs[idxs]
    #         action = batch.action[idxs]
    #         discount = batch.discount[idxs]
    #         next_obs = next_goal = batch.next_obs[idxs]
    #         if self.cfg.goal_space is not None:
    #             assert batch.next_goal is not None
    #             next_goal = batch.next_goal[idxs]
    #         if len(batch.meta) == 1 and batch.meta[0].shape[-1] == self.cfg.z_dim:
    #             z = batch.meta[0][idxs]
    #             invalid = torch.linalg.norm(z, dim=1) < 1e-15
    #             if sum(invalid):
    #                 z[invalid, :] = self.sample_z(sum(invalid)).to(self.cfg.device)
    #         else:
    #             z = self.sample_z(mini_batch_size).to(self.cfg.device)
    #             if not z.shape[-1] == self.cfg.z_dim:
    #                 raise RuntimeError("There's something wrong with the logic here")
    #         # obs = self.aug_and_encode(batch.obs)
    #         # next_obs = self.aug_and_encode(batch.next_obs)
    #         # if not self.cfg.update_encoder:
    #         #     obs = obs.detach()
    #         #     next_obs = next_obs.detach()
    #
    #         backward_input = batch.obs
    #         future_goal = batch.future_obs
    #         if self.cfg.goal_space is not None:
    #             assert batch.goal is not None
    #             backward_input = batch.goal
    #             future_goal = batch.future_goal
    #
    #         # goal = backward_input[idxs]
    #         goal_prime = backward_input[idxs_prime]
    #
    #         if self.cfg.mix_ratio > 0:
    #             mix_idxs: tp.Any = np.where(np.random.uniform(size=mini_batch_size) < self.cfg.mix_ratio)[0]
    #             part = backward_input[2 * mini_batch_size:]
    #             if not self.cfg.rand_weight:
    #                 mix_z = self.backward_net(part[mix_idxs]).detach()
    #             else:
    #                 # generate random weight
    #                 weight = torch.rand(size=(mix_idxs.shape[0], mini_batch_size)).to(self.cfg.device)
    #                 weight = F.normalize(weight, dim=1)
    #                 uniform_rdv = torch.rand(mix_idxs.shape[0], 1).to(self.cfg.device)
    #                 weight = uniform_rdv * weight
    #                 mix_z = torch.matmul(weight, self.backward_net(part).detach())
    #             if self.cfg.norm_z:
    #                 mix_z = math.sqrt(self.cfg.z_dim) * F.normalize(mix_z, dim=1)
    #             z[mix_idxs] = mix_z
    #
    #         # hindsight replay
    #         if self.cfg.future_ratio > 0:
    #             assert future_goal is not None
    #             future_idxs = np.where(np.random.uniform(size=mini_batch_size) < self.cfg.future_ratio)
    #             future_goal = future_goal[idxs][future_idxs]
    #             z[future_idxs] = self.backward_net(future_goal).detach()
    #             goal_prime[future_idxs] = future_goal
    #         metrics.update(self.update_fb(obs=obs, action=action, discount=discount,
    #                                       next_obs=next_obs, next_goal=next_goal, goal_prime=goal_prime, z=z, step=step))
    #
    #         # update actor
    #         metrics.update(self.update_actor(obs, z, step))
    #
    #         # update critic target
    #         utils.soft_update_params(self.forward_net, self.forward_target_net,
    #                                  self.cfg.fb_target_tau)
    #         utils.soft_update_params(self.backward_net, self.backward_target_net,
    #                                  self.cfg.fb_target_tau)
    #
    #     return metrics

    # def update_fb(
    #     self,
    #     obs: torch.Tensor,
    #     action: torch.Tensor,
    #     discount: torch.Tensor,
    #     next_obs: torch.Tensor,
    #     next_goal: torch.Tensor,
    #     goal_prime: torch.Tensor,
    #     z: torch.Tensor,
    #     step: int
    # ) -> tp.Dict[str, float]:
    #     metrics: tp.Dict[str, float] = {}
    #     # compute target successor measure
    #     with torch.no_grad():
    #         if self.cfg.boltzmann:
    #             dist = self.actor(next_obs, z)
    #             next_action = dist.sample()
    #         else:
    #             stddev = utils.schedule(self.cfg.stddev_schedule, step)
    #             dist = self.actor(next_obs, z, stddev)
    #             next_action = dist.sample(clip=self.cfg.stddev_clip)
    #         target_F1, target_F2 = self.forward_target_net(next_obs, z, next_action)  # batch x z_dim
    #         target_B = self.backward_target_net(goal_prime)  # batch x z_dim
    #         target_M1 = torch.einsum('sd, td -> st', target_F1, target_B)  # batch x batch
    #         target_M2 = torch.einsum('sd, td -> st', target_F2, target_B)  # batch x batch
    #         target_M = torch.min(target_M1, target_M2)
    #
    #     # compute FB loss
    #     F1, F2 = self.forward_net(obs, z, action)
    #     B = self.backward_net(next_goal)
    #     B_prime = self.backward_net(goal_prime)
    #     M1_diag = torch.einsum('sd, sd -> s', F1, B)  # batch
    #     M2_diag = torch.einsum('sd, sd -> s', F2, B)  # batch
    #     M1 = torch.einsum('sd, td -> st', F1, B_prime)  # batch x batch
    #     M2 = torch.einsum('sd, td -> st', F2, B_prime)  # batch x batch
    #     fb_loss = 0.5 * (M1 - discount * target_M).pow(2).mean() - M1_diag.mean()
    #     fb_loss += 0.5 * (M2 - discount * target_M).pow(2).mean() - M2_diag.mean()
    #
    #     # ORTHONORMALITY LOSS FOR BACKWARD EMBEDDING
    #
    #     B_B_prime = torch.matmul(B, B_prime.T)
    #     B_diag = torch.einsum('sd, sd -> s', B, B)
    #     B_prime_diag = torch.einsum('sd, sd -> s', B_prime, B_prime)
    #     orth_loss = B_B_prime.pow(2).mean() - (B_diag.mean() + B_prime_diag.mean())
    #     fb_loss += self.cfg.ortho_coef * orth_loss
    #
    #     if self.cfg.use_tb or self.cfg.use_wandb or self.cfg.use_hiplog:
    #         metrics['target_M'] = target_M.mean().item()
    #         metrics['M1'] = M1.mean().item()
    #         metrics['F1'] = F1.mean().item()
    #         metrics['B'] = B.mean().item()
    #         metrics['B_norm'] = torch.norm(B, dim=-1).mean().item()
    #         metrics['z_norm'] = torch.norm(z, dim=-1).mean().item()
    #         metrics['fb_loss'] = fb_loss.item()
    #         metrics['orth_loss'] = orth_loss.item()
    #         eye_diff = torch.matmul(B.T, B) / B.shape[0] - torch.eye(B.shape[1], device=B.device)
    #         metrics['orth_linf'] = torch.max(torch.abs(eye_diff)).item()
    #         metrics['orth_l2'] = eye_diff.norm().item() / math.sqrt(B.shape[1])
    #         if isinstance(self.fb_opt, torch.optim.Adam):
    #             metrics["fb_opt_lr"] = self.fb_opt.param_groups[0]["lr"]
    #         if self.cfg.goal_space in ["simplified_walker", "simplified_quadruped"]:
    #             metrics['max_velocity'] = goal_prime[:, -1].max().item()
    #
    #     # optimize FB
    #     if self.encoder_opt is not None:
    #         self.encoder_opt.zero_grad(set_to_none=True)
    #     self.fb_opt.zero_grad(set_to_none=True)
    #     fb_loss.backward()
    #     self.fb_opt.step()
    #     if self.encoder_opt is not None:
    #         self.encoder_opt.step()
    #     return metrics
