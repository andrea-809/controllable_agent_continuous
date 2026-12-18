# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Bit-exact regression test for FBDDPGAgent.

The golden file was produced with the original (pre-refactor) implementation.
Any refactor of fb_ddpg.py must keep the RNG call order and floating point
operation order so that this test still passes exactly.

Regenerate (only if a numerical change is intended!) with:
    FB_REGEN_GOLDEN=1 python -m pytest url_benchmark/agent/test_fb_regression.py
"""

import os
import random
import dataclasses
import typing as tp
from pathlib import Path

import numpy as np
import pytest
import torch

from url_benchmark import replay_buffer as rb
from . import fb_ddpg

GOLDEN = Path(__file__).parent / "testdata" / "fb_golden.pt"
OBS_DIM, ACTION_DIM, BATCH = 6, 3, 16
NUM_UPDATES = 3

CONFIGS: tp.Dict[str, tp.Dict[str, tp.Any]] = {
    "default": {},
    "q_loss": dict(q_loss=True),
    "boltzmann": dict(boltzmann=True),
    "no_mix": dict(mix_ratio=0.0),
    "rand_weight": dict(rand_weight=True),
    "future": dict(future_ratio=0.5),
    "additional_metric": dict(additional_metric=True),
    "no_norm_z": dict(norm_z=False),
}


class FakeReplay:
    """Deterministic fake replay loader with its own random state"""

    def __init__(self, seed: int = 12) -> None:
        self.rng = np.random.RandomState(seed)

    def sample(self, batch_size: int) -> rb.EpisodeBatch:
        def arr(*shape: int) -> np.ndarray:
            return self.rng.uniform(-1, 1, size=shape).astype(np.float32)
        return rb.EpisodeBatch(
            obs=arr(batch_size, OBS_DIM), action=arr(batch_size, ACTION_DIM),
            reward=arr(batch_size, 1), next_obs=arr(batch_size, OBS_DIM),
            discount=0.99 * np.ones((batch_size, 1), dtype=np.float32),
            future_obs=arr(batch_size, OBS_DIM),
        )


def make_agent(**overrides: tp.Any) -> fb_ddpg.FBDDPGAgent:
    params = dict(obs_shape=(OBS_DIM,), action_shape=(ACTION_DIM,), obs_type="states", device="cpu",
                  num_expl_steps=2, goal_space=None, hidden_dim=32, backward_hidden_dim=32, feature_dim=32,
                  z_dim=8, batch_size=BATCH, num_inference_steps=32, use_tb=True, use_wandb=False,
                  use_hiplog=False, update_encoder=False)
    params.update(overrides)
    cfg = fb_ddpg.FBDDPGAgentConfig(**params)  # type: ignore
    return fb_ddpg.FBDDPGAgent(**dataclasses.asdict(cfg))


def _seed(seed: int = 0) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def run_scenario(name: str) -> tp.Dict[str, tp.Any]:
    torch.use_deterministic_algorithms(True)
    _seed(0)
    agent = make_agent(**CONFIGS[name])
    replay = FakeReplay()
    out: tp.Dict[str, tp.Any] = {"metrics": []}
    for k in range(NUM_UPDATES):
        out["metrics"].append(agent.update(replay, step=2 * k))  # type: ignore
    for net in ["actor", "forward_net", "backward_net", "forward_target_net", "backward_target_net"]:
        out[net] = {x: y.detach().clone() for x, y in getattr(agent, net).state_dict().items()}
    batch = replay.sample(32).to("cpu")
    out["infer_z"] = agent.infer_meta_from_obs_and_rewards(batch.next_obs, batch.reward)["z"]
    out["infer_meta_z"] = agent.infer_meta(replay)["z"]  # type: ignore
    out["goal_z"] = agent.get_goal_meta(batch.next_obs[0].numpy())["z"]
    meta = agent.init_meta()
    out["init_z"] = meta["z"]
    obs = batch.obs[1].numpy()
    with torch.no_grad():
        out["act_eval"] = agent.act(obs, meta, 100, eval_mode=True)
        out["act_train"] = agent.act(obs, meta, 100, eval_mode=False)
        out["act_expl"] = agent.act(obs, meta, 0, eval_mode=False)
    out["actor_success"] = list(agent.actor_success)
    return out


def _assert_equal(a: tp.Any, b: tp.Any, path: str) -> None:
    if isinstance(a, dict):
        assert isinstance(b, dict) and set(a) == set(b), f"{path}: keys {set(a) ^ set(b) if isinstance(b, dict) else b}"
        for key in a:
            _assert_equal(a[key], b[key], f"{path}.{key}")
    elif isinstance(a, (list, tuple)):
        assert len(a) == len(b), path
        for k, (x, y) in enumerate(zip(a, b)):
            _assert_equal(x, y, f"{path}[{k}]")
    elif isinstance(a, torch.Tensor):
        assert torch.equal(a, b), f"{path} differs (max abs diff {(a - b).abs().max()})"
    elif isinstance(a, np.ndarray):
        np.testing.assert_array_equal(a, b, err_msg=path)
    else:
        assert a == b, f"{path}: {a} != {b}"


def regenerate() -> None:
    GOLDEN.parent.mkdir(exist_ok=True)
    torch.save({name: run_scenario(name) for name in CONFIGS}, GOLDEN)


@pytest.mark.parametrize("name", list(CONFIGS))
def test_fb_bit_exact(name: str) -> None:
    if os.environ.get("FB_REGEN_GOLDEN") == "1" and name == list(CONFIGS)[0]:
        regenerate()
    if not GOLDEN.exists():
        pytest.skip("golden file missing (generate with FB_REGEN_GOLDEN=1)")
    golden = torch.load(GOLDEN, weights_only=False)
    _assert_equal(golden[name], run_scenario(name), name)
