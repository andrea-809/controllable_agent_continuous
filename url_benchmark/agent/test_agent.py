# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

import inspect
import typing as tp
import dataclasses
from types import ModuleType
import numpy as np
import torch
import pytest
from url_benchmark import replay_buffer as rb
from url_benchmark import agent as agents
from . import fb_ddpg
from . import fb_modules


def get_cfg() -> fb_ddpg.FBDDPGAgentConfig:
    # hopefully this can get simpler soon
    return fb_ddpg.FBDDPGAgentConfig(
        obs_shape=(4,), action_shape=(3,), obs_type="state", device="cpu", num_expl_steps=1, goal_space=None
    )


def test_agent_init() -> None:
    cfg = get_cfg()
    agent = fb_ddpg.FBDDPGAgent(**dataclasses.asdict(cfg))
    b = 12
    shapes = dict(obs=(b, 4), next_obs=(b, 4), action=(b, 4), reward=(b,), discount=(b,))
    iterator = (rb.EpisodeBatch(**{x: np.random.rand(*y).astype(np.float32)
                for x, y in shapes.items()}) for _ in range(100))  # type: ignore
    meta = agent.init_meta()
    with torch.no_grad():
        action = agent.act(next(iterator).obs[0], meta, 0, eval_mode=False)
    assert action.shape == (3,)


def test_agents_config() -> None:
    cfgs = []
    for module in agents.__dict__.values():
        if isinstance(module, ModuleType):
            for obj in module.__dict__.values():
                if inspect.isclass(obj) and issubclass(obj, agents.DDPGAgentConfig):
                    if obj not in cfgs:
                        cfgs.append(obj)
    assert len(cfgs) >= 3
    for cfg in cfgs:
        # check that target and name have been updated to match the algo
        assert cfg.name.replace("_", "") in cfg.__name__.lower()
        assert cfg.name in cfg._target_


def test_multiinputs() -> None:
    m, n = [10, 12]
    x, y = (torch.rand([16, z]) for z in [m, n])
    mip = fb_modules.MultinputNet([m, n], [100, 100, 32])
    out = mip(x, y)
    assert out.shape == (16, 32)


def test_fb_variant_configs() -> None:
    from . import context_fb
    for cfg_cls in [fb_ddpg.FBDDPGAgentConfig, context_fb.ContextFBAgentConfig]:
        cfg = cfg_cls
        assert cfg.name in cfg._target_
    assert context_fb.ContextFBAgent.config_class is context_fb.ContextFBAgentConfig
    assert context_fb.ContextFBAgent.uses_context and not fb_ddpg.FBDDPGAgent.uses_context
    assert issubclass(context_fb.ContextFBAgent, agents.FBDDPGAgent)


class _ContextReplay:
    def __init__(self, obs_dim: int, action_dim: int, context_dim: int, in_meta: bool) -> None:
        self.dims = (obs_dim, action_dim, context_dim)
        self.in_meta = in_meta

    def sample(self, batch_size: int) -> rb.EpisodeBatch:
        obs_dim, action_dim, context_dim = self.dims
        def arr(*shape: int) -> np.ndarray:
            return np.random.uniform(-1, 1, size=shape).astype(np.float32)
        ctx = arr(batch_size, context_dim)
        batch = rb.EpisodeBatch(obs=arr(batch_size, obs_dim), action=arr(batch_size, action_dim),
                                reward=arr(batch_size, 1), next_obs=arr(batch_size, obs_dim),
                                discount=np.ones((batch_size, 1), dtype=np.float32),
                                future_obs=arr(batch_size, obs_dim),
                                meta={"context": ctx} if self.in_meta else {})
        if not self.in_meta:  # emulate the dedicated EpisodeBatch fields
            batch.context = ctx  # type: ignore
            batch.next_context = ctx  # type: ignore
            batch.future_context = ctx  # type: ignore
        return batch


def _small_fb_params(**kwargs: tp.Any) -> tp.Dict[str, tp.Any]:
    params = dict(obs_shape=(5,), action_shape=(2,), obs_type="states", device="cpu", num_expl_steps=1,
                  goal_space=None, hidden_dim=16, backward_hidden_dim=16, feature_dim=16, z_dim=4,
                  batch_size=8, num_inference_steps=16, use_tb=True, use_wandb=False, use_hiplog=False,
                  update_encoder=False, future_ratio=0.5)
    params.update(kwargs)
    return params


@pytest.mark.parametrize("in_meta", [True, False])
@pytest.mark.parametrize("ctx_in_backward", [True, False])
def test_context_fb_smoke(in_meta: bool, ctx_in_backward: bool) -> None:
    from . import context_fb
    agent = context_fb.ContextFBAgent(**_small_fb_params(context_dim=3, ctx_in_backward=ctx_in_backward))
    replay = _ContextReplay(5, 2, 3, in_meta=in_meta)
    for step in [0, 2, 4]:
        metrics = agent.update(replay, step)  # type: ignore
    assert "fb_loss" in metrics and np.isfinite(metrics["fb_loss"])
    meta = agent.infer_meta(replay)  # type: ignore
    assert meta["z"].shape == (4,)
    batch = replay.sample(8).to("cpu")
    meta = agent.infer_meta_from_obs_and_rewards(batch.next_obs, batch.reward, context=batch.meta.get("context", batch.context))  # type: ignore
    goal_meta = agent.get_goal_meta(batch.next_obs[0].numpy(), context=np.zeros(3, dtype=np.float32))
    assert goal_meta["z"].shape == (4,)
    with torch.no_grad():
        action = agent.act(batch.obs[0].numpy(), meta, 10, eval_mode=True, context=np.zeros(3, dtype=np.float32))
    assert action.shape == (2,)
    with pytest.raises(ValueError):
        agent.act(batch.obs[0].numpy(), meta, 10, eval_mode=True)


def test_classic_fb_ignores_context() -> None:
    agent = fb_ddpg.FBDDPGAgent(**_small_fb_params())
    replay = _ContextReplay(5, 2, 3, in_meta=False)
    agent.update(replay, 0)  # type: ignore
    meta = agent.init_meta()
    obs = np.zeros(5, dtype=np.float32)
    with torch.no_grad():
        a1 = agent.act(obs, meta, 10, eval_mode=True)
        a2 = agent.act(obs, meta, 10, eval_mode=True, context=np.ones(3, dtype=np.float32))
    np.testing.assert_array_equal(a1, a2)
