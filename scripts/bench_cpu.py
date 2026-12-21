# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Chooses --threads-per-job for a CPU server by measuring the real throughput under load.

For each candidate thread count t, it runs P = min(runs, cpus // t) processes AT THE SAME TIME
(as the sweep would), each doing full-size agent updates with t torch threads, and reports the
time per update and the resulting wall-clock estimates for the offline sweep and the RND collection.

Usage (from the repository root, takes a few minutes):
    MUJOCO_GL=disable python scripts/bench_cpu.py --runs 40 --num-grad-steps 1000000
    MUJOCO_GL=disable python scripts/bench_cpu.py --threads 1 2 4 --updates 20 --agents fb_ddpg
"""

import argparse
import math
import multiprocessing
import os
import statistics
import sys
import time
import typing as tp
from pathlib import Path

ROOT = Path(__file__).absolute().parents[1]
os.environ.setdefault("MUJOCO_GL", "disable")


def _make(agent_name: str, task: str) -> tp.Tuple[tp.Any, tp.Any, tp.Any]:
    """Builds the env, the agent (default hydra config) and a small replay buffer of random episodes"""
    sys.path.insert(0, str(ROOT))
    import numpy as np
    from hydra import compose, initialize_config_dir
    from url_benchmark import pretrain  # registers the configs  # pylint: disable=unused-import
    from url_benchmark import dmc
    from url_benchmark.custom_dmc_tasks.wind import WindConfig
    from url_benchmark.in_memory_replay_buffer import ReplayBuffer
    with initialize_config_dir(config_dir=str(ROOT / "url_benchmark"), version_base="1.1"):
        cfg = compose("base_config", overrides=[f"agent={agent_name}", f"task={task}", "device=cpu",
                                                "use_tb=false", "use_wandb=false", "use_hiplog=false"])
    env = dmc.make(task, "states", 1, 1, seed=0, wind=WindConfig(split="quadrant_holdout_3", phase="all"))
    agent = pretrain.make_agent(cfg.obs_type, env.observation_spec(), env.action_spec(),
                                cfg.num_seed_frames // cfg.action_repeat, cfg.agent)
    buffer = ReplayBuffer(max_episodes=3, discount=cfg.discount, future=cfg.future)
    rng = np.random.RandomState(0)
    spec = env.action_spec()
    for _ in range(3):
        ts = env.reset()
        buffer.add(ts, {})
        while not ts.last():
            ts = env.step(rng.uniform(-1, 1, spec.shape).astype(np.float32))
            buffer.add(ts, {})
    return env, agent, buffer


def _worker(agent_name: str, task: str, threads: int, updates: int, barrier: tp.Any, out: tp.Any) -> None:
    sys.path.insert(0, str(ROOT))
    from url_benchmark import utils
    utils.set_num_threads(threads)
    import numpy as np
    import torch
    env, agent, buffer = _make(agent_name, task)
    # warm up, then wait for all workers so that the timed part runs under full load
    # step=0 always passes the "step % update_every_steps" test, so every call is a real update
    for _ in range(3):
        agent.update(buffer, 0)
    barrier.wait()
    t0 = time.perf_counter()
    for _ in range(updates):
        agent.update(buffer, 0)
    update_ms = 1e3 * (time.perf_counter() - t0) / updates
    # env step + action selection (used for collection and evaluation estimates)
    spec = env.action_spec()
    meta = agent.init_meta()
    ts = env.reset()
    t0 = time.perf_counter()
    n = 300
    for _ in range(n):
        with torch.no_grad():
            action = agent.act(ts.observation, meta, 10 ** 9, eval_mode=True)
        ts = env.step(np.asarray(action, dtype=np.float32).reshape(spec.shape))
        if ts.last():
            ts = env.reset()
    step_ms = 1e3 * (time.perf_counter() - t0) / n
    out.put((update_ms, step_ms))


def measure(agent_name: str, task: str, threads: int, procs: int, updates: int) -> tp.Tuple[float, float]:
    ctx = multiprocessing.get_context("spawn")
    barrier = ctx.Barrier(procs)
    out = ctx.Queue()
    ps = [ctx.Process(target=_worker, args=(agent_name, task, threads, updates, barrier, out)) for _ in range(procs)]
    for p in ps:
        p.start()
    results = [out.get() for _ in ps]
    for p in ps:
        p.join()
    return statistics.median(r[0] for r in results), statistics.median(r[1] for r in results)


def _hours(seconds: float) -> str:
    return f"{seconds / 3600:.1f} h"


def main(argv: tp.Optional[tp.Sequence[str]] = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--cpus", type=int, default=None, help="cores to use (default: all available)")
    parser.add_argument("--threads", type=int, nargs="+", default=[1, 2, 4, 8])
    parser.add_argument("--runs", type=int, default=40, help="runs in the sweep (agents x folds x seeds)")
    parser.add_argument("--num-grad-steps", type=int, default=1_000_000)
    parser.add_argument("--frames", type=int, default=5_000_000, help="exploration frames to collect")
    parser.add_argument("--updates", type=int, default=30, help="timed updates per process")
    parser.add_argument("--agents", nargs="+", default=["fb_ddpg", "rnd"])
    parser.add_argument("--task", default="antwind_stand")
    args = parser.parse_args(argv)
    sys.path.insert(0, str(ROOT))
    from controllable_agent import cpu_launcher
    cpus = args.cpus or cpu_launcher.available_cpus()
    print(f"{cpus} cpus available, runs={args.runs}, num_grad_steps={args.num_grad_steps}, frames={args.frames}")
    for agent_name in args.agents:
        print(f"\n== {agent_name} ==")
        best: tp.Optional[tp.Tuple[float, int]] = None
        for t in args.threads:
            if t > cpus:
                continue
            if agent_name == "rnd":  # collection: one shard per slot
                procs = cpus // t
            else:
                procs = max(1, min(args.runs, cpus // t))
            update_ms, step_ms = measure(agent_name, args.task, t, procs, args.updates)
            if agent_name == "rnd":
                every = 2  # update_every_steps of the ddpg-based explorers
                per_shard = args.frames / procs
                wall = per_shard * (step_ms + update_ms / every) / 1e3
                line = (f"threads={t:>2} shards={procs:>3}: update {update_ms:7.1f} ms, env+act {step_ms:5.2f} ms"
                        f" -> collection ~{_hours(wall)}")
            else:
                waves = math.ceil(args.runs / procs)
                wall = waves * args.num_grad_steps * update_ms / 1e3
                line = (f"threads={t:>2} parallel runs={procs:>3}: update {update_ms:7.1f} ms"
                        f" ({1e3 * procs / update_ms:6.1f} updates/s total) -> sweep ~{_hours(wall)}"
                        f" ({waves} wave(s))")
            print(line, flush=True)
            if best is None or wall < best[0]:
                best = (wall, t)
        if best is not None:
            print(f"-> best for {agent_name}: --threads-per-job {best[1]} (~{_hours(best[0])})")
    print("\nThe estimates exclude the periodic evaluation (~5-10% with the defaults) and data loading.")


if __name__ == "__main__":
    main()
