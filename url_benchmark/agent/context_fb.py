# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Context-conditioned Forward-Backward agent.

Template / example of an FB variant built on the FBDDPGAgent hooks:
the environment context c (eg: wind = [w cos θ, w sin θ, w]) is concatenated
to the inputs of F(s, a, z, c), of the actor π(s, z, c) and optionally of B(s, c).

This variant uses the *privileged* context (given by the environment / stored in the
replay buffer). A variant inferring c from history would override `act` / the
workspace hooks instead.
"""

import dataclasses
import typing as tp

import torch
from hydra.core.config_store import ConfigStore

from .fb_ddpg import FBDDPGAgent, FBDDPGAgentConfig, OptTensor


@dataclasses.dataclass
class ContextFBAgentConfig(FBDDPGAgentConfig):
    # @package agent
    _target_: str = "url_benchmark.agent.context_fb.ContextFBAgent"
    name: str = "context_fb"
    context_dim: int = 3  # wind context [w cos θ, w sin θ, w]
    ctx_in_backward: bool = True  # condition B on the context as well


cs = ConfigStore.instance()
cs.store(group="agent", name="context_fb", node=ContextFBAgentConfig)


class ContextFBAgent(FBDDPGAgent):
    config_class = ContextFBAgentConfig
    uses_context = True

    # input dims of the networks
    def _actor_input_dim(self) -> int:
        return self.obs_dim + self.cfg.context_dim

    def _forward_input_dim(self) -> int:
        return self.obs_dim + self.cfg.context_dim

    def _backward_input_dim(self) -> int:
        return self.goal_dim + (self.cfg.context_dim if self.cfg.ctx_in_backward else 0)

    def _cat(self, x: torch.Tensor, ctx: OptTensor) -> torch.Tensor:
        if ctx is None:
            raise ValueError(f"{self.__class__.__name__} requires a context (got None): make sure the env "
                             "provides time_step.context and the replay buffer stores it")
        return torch.cat([x, ctx.to(x.dtype)], dim=-1)

    # representation hooks
    def forward_repr(self, obs: torch.Tensor, z: torch.Tensor, action: torch.Tensor,
                     ctx: OptTensor = None, target: bool = False) -> tp.Tuple[torch.Tensor, torch.Tensor]:
        return super().forward_repr(self._cat(obs, ctx), z, action, target=target)

    def backward_repr(self, goal: torch.Tensor, ctx: OptTensor = None, target: bool = False) -> torch.Tensor:
        if self.cfg.ctx_in_backward:
            goal = self._cat(goal, ctx)
        return super().backward_repr(goal, target=target)

    def actor_dist(self, obs: torch.Tensor, z: torch.Tensor, step: int, ctx: OptTensor = None) -> tp.Any:
        return super().actor_dist(self._cat(obs, ctx), z, step)
