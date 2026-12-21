# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Tests of the CPU-parallel tooling: off_diagonal, merge_buffers, cpu_launcher, collect/sweep commands"""

import sys
import typing as tp
from pathlib import Path

import numpy as np
import pytest
import torch

from url_benchmark import utils
from url_benchmark import merge_buffers
from url_benchmark.in_memory_replay_buffer import ReplayBuffer


@pytest.mark.parametrize("n", [2, 7, 64])
def test_off_diagonal_matches_mask(n: int) -> None:
    torch.manual_seed(n)
    x = torch.randn(n, n, requires_grad=True)
    t = torch.randn(n, n)
    ref = (x - t)[~torch.eye(n).bool()]
    out = utils.off_diagonal(x - t)
    assert out.shape == (n - 1, n)
    assert torch.equal(ref, out.reshape(-1))
    g_ref, = torch.autograd.grad(ref.pow(2).mean(), x)
    g_out, = torch.autograd.grad(out.pow(2).mean(), x)
    assert torch.equal(g_ref, g_out)


def _fake_buffer(num: int, seed: int, with_z: bool = False) -> ReplayBuffer:
    rng = np.random.RandomState(seed)
    buffer = ReplayBuffer(max_episodes=num, discount=0.99, future=0.99)
    T = 5
    buffer._storage = {  # pylint: disable=protected-access
        "observation": rng.randn(num, T + 1, 4).astype(np.float32),
        "action": rng.randn(num, T + 1, 2).astype(np.float32),
        "reward": rng.randn(num, T + 1, 1).astype(np.float32),
        "discount": np.ones((num, T + 1, 1), np.float32),
        "physics": rng.randn(num, T + 1, 6).astype(np.float32),
        "context": rng.randn(num, T + 1, 3).astype(np.float32),
    }
    if with_z:
        buffer._storage["z"] = rng.randn(num, T + 1, 8).astype(np.float32)  # pylint: disable=protected-access
    buffer._episodes_length[:] = T  # pylint: disable=protected-access
    buffer._idx = 0  # pylint: disable=protected-access
    buffer._full = True  # pylint: disable=protected-access
    return buffer


def test_merge_buffers(tmp_path: Path) -> None:
    a, b = _fake_buffer(3, 0, with_z=True), _fake_buffer(2, 1)
    for name, buf in [("a.pt", a), ("b.pt", b)]:
        torch.save({"replay_loader": buf, "agent": None}, tmp_path / name)
    merged = merge_buffers.merge_files([tmp_path / "a.pt", tmp_path / "b.pt"], tmp_path / "out" / "m.pt")
    assert len(merged) == 5 and "z" not in merged._storage  # pylint: disable=protected-access
    np.testing.assert_array_equal(merged._storage["observation"][3:], b._storage["observation"])  # pylint: disable=protected-access
    np.testing.assert_array_equal(merged.episode_context(), np.concatenate([a.episode_context(), b.episode_context()]))
    loaded = torch.load(tmp_path / "out" / "m.pt", weights_only=False)["replay_loader"]
    batch = loaded.sample(16)
    assert batch.obs.shape == (16, 4) and batch.context.shape == (16, 3)


def test_cpu_launcher_runs_and_skips(tmp_path: Path) -> None:
    from controllable_agent import cpu_launcher  # pylint: disable=import-outside-toplevel
    script = "import os, sys; print(os.environ['OMP_NUM_THREADS'], os.environ['MUJOCO_GL']); sys.exit(int(sys.argv[1]))"
    jobs = [cpu_launcher.Job(name=f"job{k}", log_dir=tmp_path,
                             commands=[[sys.executable, "-c", script, "0"], [sys.executable, "-c", script, str(k)]])
            for k in range(3)]
    codes = cpu_launcher.run_jobs(jobs, threads=2, cpus=4, verbose=False)
    assert codes == {"job0": 0, "job1": 1, "job2": 2}
    assert jobs[0].is_done() and not jobs[1].is_done()
    log = jobs[0].log_file.read_text()
    assert log.count("2 ") >= 2  # OMP_NUM_THREADS=2 printed by both commands
    assert "FAILED" in jobs[1].log_file.read_text()
    jobs[0].log_file.unlink()
    codes = cpu_launcher.run_jobs(jobs[:1], threads=1, cpus=1, verbose=False)
    assert codes == {"job0": 0} and not jobs[0].log_file.exists()  # skipped, already done
    assert cpu_launcher.auto_threads_per_job(40, 64) == 1
    assert cpu_launcher.auto_threads_per_job(8, 64) == 4
    assert cpu_launcher.auto_threads_per_job(16, 32) == 2


def test_collect_and_sweep_commands(tmp_path: Path) -> None:
    from controllable_agent import collect_antwind, sweep_antwind  # pylint: disable=import-outside-toplevel
    jobs = collect_antwind.build_jobs(tmp_path, frames=10_000, shards=4, threads=1)
    assert len(jobs) == 4
    args = [dict(x.split("=", 1) for x in j.commands[0] if "=" in x) for j in jobs]
    assert {a["seed"] for a in args} == {"1", "2", "3", "4"}
    assert all(a["num_train_frames"] == "3010" and a["replay_buffer_episodes"] == "4" for a in args)
    assert all(a["wind.train_phase"] == "all" and a["num_threads"] == "1" for a in args)
    assert len(collect_antwind.shard_checkpoints(jobs)) == 4
    commands = sweep_antwind.build_commands(str(tmp_path / "b.pt"), seeds=[1], agents=["fb_ddpg", "context_fb"],
                                            device="cpu", output_dir=str(tmp_path), num_threads=2)
    sweep_jobs = sweep_antwind.build_jobs(commands, str(tmp_path), eval_after=True, eval_workers=2)
    assert len(sweep_jobs) == 8 and all(len(j.commands) == 2 for j in sweep_jobs)
    assert all("num_threads=2" in j.commands[0] for j in sweep_jobs)
    ctx_eval = [j.commands[1] for j in sweep_jobs if j.name.startswith("context_fb")]
    assert all("privileged_context=1" in c and "workers=2" in c for c in ctx_eval)
    heldout = {next(x for x in j.commands[1] if x.startswith("heldout_quadrant=")) for j in sweep_jobs}
    assert heldout == {f"heldout_quadrant={k}" for k in range(4)}
    sweep_antwind.main(["--buffer", str(tmp_path / "b.pt"), "--dry-run", "--seeds", "1", "--device", "cpu",
                        "--cpus", "8", "--eval-after"])
    collect_antwind.main(["--frames", "4000", "--shards", "2", "--output-dir", str(tmp_path / "c"), "--dry-run"])
