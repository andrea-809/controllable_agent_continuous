# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

import typing as tp
import sys
from pathlib import Path
import subprocess
import numpy as np
import pytest


def _run(tmp_path: Path, **params: tp.Any) -> None:
    folder = Path(__file__).parents[1] / "url_benchmark"
    assert folder.exists()
    string = " ".join(f"{x}={y}" for (x, y) in params.items())
    command = (
        f"{sys.executable} -m url_benchmark.pretrain device=cpu hydra.run.dir={tmp_path} final_tests=0 "
        + string
    )
    print(f"Running: {command}")
    subprocess.check_call(command.split())


@pytest.mark.parametrize(
    "agent", ["aps", "diayn", "rnd", "proto"]
)  # test most important ones
def test_pretrain_from_commandline(agent: str, tmp_path: Path) -> None:
    _run(
        tmp_path,
        agent=agent,
        num_train_frames=1011,
        num_eval_episodes=1,
        num_seed_frames=1010,
        replay_buffer_episodes=2,
    )


def test_pretrain_from_commandline_fb_with_goal(tmp_path: Path) -> None:
    _run(
        tmp_path,
        agent="fb_ddpg",
        num_train_frames=1,
        num_eval_episodes=1,
        replay_buffer_episodes=2,
        goal_space="simplified_walker",
        use_hiplog=True,
    )
    assert (tmp_path / "hip.log").exists()


# # # Ant Wind # # #

def _has_antwind() -> bool:
    try:
        from url_benchmark.custom_dmc_tasks import wind  # noqa  # pylint: disable=unused-import,import-outside-toplevel
    except ImportError:
        return False
    return True


_SMALL_FB = dict(**{"agent.batch_size": 32, "agent.num_inference_steps": 64, "agent.hidden_dim": 32})


def _run_module(module: str, tmp_path: Path, **params: tp.Any) -> None:
    string = " ".join(f"{x}={y}" for (x, y) in params.items())
    command = f"{sys.executable} -m {module} device=cpu hydra.run.dir={tmp_path} " + string
    print(f"Running: {command}")
    subprocess.check_call(command.split())


def _eval_columns(tmp_path: Path) -> tp.List[str]:
    import csv  # pylint: disable=import-outside-toplevel
    with (tmp_path / "eval.csv").open() as f:
        return list(next(csv.reader(f)))


@pytest.mark.parametrize("agent", ["rnd", "fb_ddpg"])
def test_pretrain_antwind(agent: str, tmp_path: Path) -> None:
    if not _has_antwind():
        pytest.skip("antwind is not available")
    params: tp.Dict[str, tp.Any] = dict(agent=agent, task="antwind_stand", num_train_frames=1011, num_eval_episodes=1,
                                        num_seed_frames=1000, replay_buffer_episodes=2, final_tests=0,
                                        **{"wind.eval_angles_per_quadrant": 1, "wind.split": "quadrant_holdout_2"})
    if agent == "fb_ddpg":
        params.update(_SMALL_FB)
    _run_module("url_benchmark.pretrain", tmp_path, **params)
    columns = _eval_columns(tmp_path)
    for key in ["train_mix", "q0", "q1", "q2", "q3", "heldout", "train_quadrants"]:
        assert f"{key}_episode_reward" in columns, f"Missing {key} in {columns}"
    for key in ["generalization_gap", "heldout_quadrant"]:
        assert key in columns
    import pandas as pd  # pylint: disable=import-outside-toplevel
    df = pd.read_csv(tmp_path / "eval.csv")
    assert (df.heldout_quadrant == 2).all()
    np_close = (df.heldout_episode_reward - df.q2_episode_reward).abs().max()
    assert np_close < 1e-6, "Held-out quadrant should be q2"
    # the replay buffer stores the wind context of every episode
    import torch  # pylint: disable=import-outside-toplevel
    payload = torch.load(tmp_path / "models" / "latest.pt", weights_only=False)
    buffer = payload["replay_loader"]
    assert buffer.has_context
    assert buffer.episode_context().shape == (len(buffer), 3)
    from url_benchmark.custom_dmc_tasks import wind  # pylint: disable=import-outside-toplevel
    angles = np.degrees(np.arctan2(buffer.episode_context()[:, 1], buffer.episode_context()[:, 0])) % 360
    assert not any(wind.quadrant_of(a) == 2 for a in angles), "Training env should never sample the held-out quadrant"


def test_offline_antwind_fold(tmp_path: Path) -> None:
    """Offline regime: train FB on an exploration buffer, dropping the held-out quadrant episodes,
    and the same buffer through the exported npz dataset
    """
    if not _has_antwind():
        pytest.skip("antwind is not available")
    import torch  # pylint: disable=import-outside-toplevel
    from url_benchmark import export_dataset  # pylint: disable=import-outside-toplevel
    from url_benchmark.in_memory_replay_buffer import ReplayBuffer  # pylint: disable=import-outside-toplevel
    # collect a tiny "exploration" dataset with all quadrants
    expl = tmp_path / "expl"
    _run_module("url_benchmark.pretrain", expl, agent="rnd", task="antwind_stand", num_train_frames=3011,
                num_eval_episodes=1, num_seed_frames=1000, replay_buffer_episodes=4, final_tests=0,
                eval_every_frames=100000, **{"wind.train_phase": "all", "wind.eval_angles_per_quadrant": 1})
    buffer: ReplayBuffer = torch.load(expl / "models" / "latest.pt", weights_only=False)["replay_loader"]
    assert len(buffer) == 3
    # export / reload as npz dataset
    ds = tmp_path / "datasets"
    meta_fp = export_dataset.export(expl / "models" / "latest.pt", ds / "antwind" / "rnd" / "buffer")
    import json  # pylint: disable=import-outside-toplevel
    meta = json.loads(meta_fp.read_text())
    assert meta["num_episodes"] == 3 and meta["has_context"]
    assert sum(meta["episodes_per_quadrant"]) == 3
    loaded = ReplayBuffer(max_episodes=3, discount=0.99, future=0.99)
    loaded.load(None, ds / "antwind" / "rnd" / "buffer", relabel=False)
    np.testing.assert_array_equal(loaded.episode_context(), buffer.episode_context())
    assert loaded.sample(16).context.shape == (16, 3)
    # offline training on one fold, choose as held-out the quadrant of the first episode
    first_quadrant = export_dataset.wind_table(buffer.episode_context())[0]["quadrant"]
    run = tmp_path / "offline"
    _run_module("url_benchmark.train_offline", run, agent="fb_ddpg", task="antwind_stand",
                load_replay_buffer=expl / "models" / "latest.pt", final_tests=0, num_grad_steps=12,
                eval_every_steps=10, log_every_steps=10, num_eval_episodes=1, custom_reward="antwind_run0",
                **{"wind.split": f"quadrant_holdout_{first_quadrant}", "wind.eval_angles_per_quadrant": 1}, **_SMALL_FB)
    trained = torch.load(run / "models" / "latest.pt", weights_only=False)["replay_loader"]
    quadrants = [e["quadrant"] for e in export_dataset.wind_table(trained.episode_context())]
    assert first_quadrant not in quadrants
    assert len(trained) == sum(e["quadrant"] != first_quadrant for e in meta["episodes"])


def test_sweep_antwind_dry_run(tmp_path: Path) -> None:
    from controllable_agent import sweep_antwind  # pylint: disable=import-outside-toplevel
    commands = sweep_antwind.build_commands(str(tmp_path / "buffer.pt"), seeds=[1, 2], output_dir=str(tmp_path))
    assert len(commands) == 2 * 4 * 2
    assert all("url_benchmark.train_offline" in c for c in commands)
    splits = {x for c in commands for x in c if x.startswith("wind.split=")}
    assert splits == {f"wind.split=quadrant_holdout_{k}" for k in range(4)}
    sweep_antwind.main(["--buffer", str(tmp_path / "buffer.pt"), "--dry-run", "--seeds", "1"])
