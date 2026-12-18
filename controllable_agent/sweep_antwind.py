# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Sweep for the Ant Wind generalization study (offline regime):
seeds x held-out quadrant (4-fold cross-quadrant) x agents, all trained on the SAME
exploration dataset, each fold dropping the episodes whose wind is in the held-out quadrant.

Examples:
    # print the commands only
    python -m controllable_agent.sweep_antwind --buffer /abs/path/to/rnd/models/latest.pt --dry-run
    # run locally, 2 jobs at a time
    python -m controllable_agent.sweep_antwind --buffer ... --launcher local --workers 2 --device cpu
    # slurm (requires submitit)
    python -m controllable_agent.sweep_antwind --buffer ... --launcher slurm --partition learnlab
"""

import argparse
import concurrent.futures
import contextlib
import itertools
import shlex
import subprocess
import sys
import typing as tp
from pathlib import Path

try:
    from controllable_agent.executor import batch_if_available
except ImportError:  # executor.py requires nevergrad, which is optional
    @contextlib.contextmanager  # type: ignore
    def batch_if_available(executor: tp.Any) -> tp.Iterator[None]:
        if hasattr(executor, "batch"):
            with executor.batch():
                yield
        else:
            yield

ROOT = Path(__file__).absolute().parents[1]


def build_commands(
    buffer: str,
    seeds: tp.Sequence[int] = (1, 2, 3, 4, 5),
    heldout: tp.Sequence[int] = (0, 1, 2, 3),
    agents: tp.Sequence[str] = ("fb_ddpg", "context_fb"),
    task: str = "antwind_stand",
    custom_reward: tp.Optional[str] = "antwind_run0",
    num_grad_steps: int = 1_000_000,
    device: str = "cuda",
    output_dir: str = "exp_sweep_antwind",
    extra: tp.Sequence[str] = (),
) -> tp.List[tp.List[str]]:
    """Returns one train_offline command per (agent, held-out quadrant, seed)"""
    commands = []
    for agent, quadrant, seed in itertools.product(agents, heldout, seeds):
        run_dir = Path(output_dir).absolute() / f"{agent}_heldout{quadrant}_seed{seed}"
        overrides = [
            f"agent={agent}",
            f"task={task}",
            f"load_replay_buffer={Path(buffer).absolute()}",
            f"wind.split=quadrant_holdout_{quadrant}",
            "wind.filter_replay_buffer=true",
            f"seed={seed}",
            f"num_grad_steps={num_grad_steps}",
            f"device={device}",
            f"hydra.run.dir={run_dir}",
        ]
        if custom_reward:
            overrides.append(f"custom_reward={custom_reward}")
        overrides.extend(extra)
        commands.append([sys.executable, "-m", "url_benchmark.train_offline"] + overrides)
    return commands


def _run(command: tp.List[str]) -> int:
    return subprocess.call(command, cwd=str(ROOT))


def main(argv: tp.Optional[tp.Sequence[str]] = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--buffer", required=True,
                        help="checkpoint containing the exploration replay buffer (eg: RND pretrain latest.pt)")
    parser.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3, 4, 5])
    parser.add_argument("--heldout", type=int, nargs="+", default=[0, 1, 2, 3])
    parser.add_argument("--agents", nargs="+", default=["fb_ddpg", "context_fb"])
    parser.add_argument("--task", default="antwind_stand")
    parser.add_argument("--custom-reward", default="antwind_run0",
                        help="task used for the periodic evaluation (z inferred from relabeled rewards), '' to disable")
    parser.add_argument("--num-grad-steps", type=int, default=1_000_000)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--output-dir", default="exp_sweep_antwind")
    parser.add_argument("--launcher", choices=["local", "slurm"], default="local")
    parser.add_argument("--workers", type=int, default=1, help="parallel jobs for the local launcher")
    parser.add_argument("--partition", default="learnlab")
    parser.add_argument("--timeout-min", type=int, default=4300)
    parser.add_argument("--dry-run", action="store_true", help="only print the commands")
    parser.add_argument("extra", nargs="*", help="additional hydra overrides, eg: agent.batch_size=512")
    args = parser.parse_args(argv)

    commands = build_commands(args.buffer, seeds=args.seeds, heldout=args.heldout, agents=args.agents,
                              task=args.task, custom_reward=args.custom_reward or None,
                              num_grad_steps=args.num_grad_steps, device=args.device,
                              output_dir=args.output_dir, extra=args.extra)
    print(f"{len(commands)} runs ({len(args.agents)} agents x {len(args.heldout)} folds x {len(args.seeds)} seeds)")
    if args.dry_run:
        for cmd in commands:
            print(" ".join(shlex.quote(c) for c in cmd))
        return
    if args.launcher == "local":
        with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as executor:
            codes = list(executor.map(_run, commands))
        failed = [" ".join(c) for c, code in zip(commands, codes) if code]
        print(f"{len(commands) - len(failed)}/{len(commands)} runs succeeded")
        for cmd in failed:
            print(f"FAILED: {cmd}")
        return
    import submitit  # pylint: disable=import-outside-toplevel
    executor = submitit.AutoExecutor(folder=Path(args.output_dir).absolute() / ".slurm")
    executor.update_parameters(timeout_min=args.timeout_min, slurm_partition=args.partition,
                               cpus_per_task=10, gpus_per_node=1, tasks_per_node=1, nodes=1, mem_gb=200)
    jobs = []
    with batch_if_available(executor):
        for cmd in commands:
            jobs.append(executor.submit(_run, cmd))
    print(f"Submitted {len(jobs)} jobs to {args.partition}")


if __name__ == "__main__":
    main()
