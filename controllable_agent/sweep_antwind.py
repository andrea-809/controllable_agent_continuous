# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Sweep for the Ant Wind generalization study (offline regime):
seeds x held-out quadrant (4-fold cross-quadrant) x agents, all trained on the SAME
exploration dataset, each fold dropping the episodes whose wind is in the held-out quadrant.

Examples:
    # print the commands only
    python -m controllable_agent.sweep_antwind --buffer /abs/path/to/rnd_merged.pt --dry-run
    # multi-core CPU server (no GPU): as many runs side by side as cores / threads-per-job,
    # each followed by the zero-shot evaluation on all winds
    python -m controllable_agent.sweep_antwind --buffer ... --launcher local --device cpu \
        --threads-per-job 1 --eval-after
    # slurm (requires submitit), CPU-only partition
    python -m controllable_agent.sweep_antwind --buffer ... --launcher slurm --partition cpu --gpus 0 --device cpu
"""

import argparse
import contextlib
import itertools
import shlex
import subprocess
import sys
import typing as tp
from pathlib import Path

from controllable_agent import cpu_launcher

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


def run_dir_of(output_dir: tp.Union[str, Path], agent: str, quadrant: int, seed: int) -> Path:
    return Path(output_dir).absolute() / f"{agent}_heldout{quadrant}_seed{seed}"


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
    num_threads: tp.Optional[int] = None,
) -> tp.List[tp.List[str]]:
    """Returns one train_offline command per (agent, held-out quadrant, seed)"""
    commands = []
    for agent, quadrant, seed in itertools.product(agents, heldout, seeds):
        run_dir = run_dir_of(output_dir, agent, quadrant, seed)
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
        if num_threads is not None:
            overrides.append(f"num_threads={num_threads}")
        if custom_reward:
            overrides.append(f"custom_reward={custom_reward}")
        overrides.extend(extra)
        commands.append([sys.executable, "-m", "url_benchmark.train_offline"] + overrides)
    return commands


def eval_command(run_dir: Path, quadrant: int, agent: str, seed: int, workers: int = 1,
                 eval_args: tp.Sequence[str] = ()) -> tp.List[str]:
    """Zero-shot evaluation of a finished run on all winds (url_benchmark.eval.runner)"""
    args = [f"snapshot={run_dir / 'models' / 'latest.pt'}", f"heldout_quadrant={quadrant}",
            f"out_dir={run_dir / 'eval'}", f"workers={workers}", f"seed={seed}", "device=cpu",
            f"info.agent_name={agent}"]
    if agent == "context_fb":
        args.append("privileged_context=1")
    args.extend(eval_args)
    return [sys.executable, "-m", "url_benchmark.eval.runner"] + args


def build_jobs(commands: tp.Sequence[tp.List[str]], output_dir: str, eval_after: bool = False,
               eval_workers: int = 1, eval_args: tp.Sequence[str] = ()) -> tp.List[cpu_launcher.Job]:
    """Wraps each train command in a job (optionally followed by its evaluation)"""
    jobs = []
    for cmd in commands:
        opts = dict(x.split("=", 1) for x in cmd if "=" in x and not x.startswith("-"))
        run_dir = Path(opts["hydra.run.dir"])
        steps = [list(cmd)]
        if eval_after:
            steps.append(eval_command(run_dir, int(opts["wind.split"].rsplit("_", 1)[1]), opts["agent"],
                                      int(opts["seed"]), workers=eval_workers, eval_args=eval_args))
        jobs.append(cpu_launcher.Job(name=run_dir.name, commands=steps,
                                     log_dir=Path(output_dir).absolute() / "logs"))
    return jobs


def _run(commands: tp.Sequence[tp.List[str]]) -> int:
    """Runs the commands of one job in sequence (used by the slurm launcher)"""
    for cmd in commands:
        code = subprocess.call(cmd, cwd=str(ROOT))
        if code:
            return code
    return 0


def main(argv: tp.Optional[tp.Sequence[str]] = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--buffer", required=True,
                        help="checkpoint containing the exploration replay buffer (eg: collect_antwind's rnd_merged.pt)")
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
    # CPU server options (local launcher)
    parser.add_argument("--cpus", type=int, default=None, help="cores to use (default: all available)")
    parser.add_argument("--threads-per-job", type=int, default=None,
                        help="torch threads per run (default: cpus // runs, between 1 and 4)")
    parser.add_argument("--workers", type=int, default=None,
                        help="max runs at the same time (default: cpus // threads-per-job)")
    parser.add_argument("--pin", action="store_true", help="pin each run to its own cores (Linux)")
    parser.add_argument("--rerun-done", action="store_true", help="also relaunch runs marked as done")
    parser.add_argument("--stagger-sec", type=float, default=15.0,
                        help="delay between the starts of the first runs (limits the dataset-loading memory peak)")
    parser.add_argument("--eval-after", action="store_true",
                        help="run url_benchmark.eval.runner on each run once its training is done")
    parser.add_argument("--eval-args", nargs="*", default=[],
                        help="key=value arguments for the eval runner, eg: step_deg=45 n_episodes=2")
    # slurm options
    parser.add_argument("--partition", default="learnlab")
    parser.add_argument("--gpus", type=int, default=1, help="gpus per slurm job (0 for CPU partitions)")
    parser.add_argument("--mem-gb", type=int, default=None, help="memory per slurm job (default: 200 with gpu, 16 without)")
    parser.add_argument("--timeout-min", type=int, default=4300)
    parser.add_argument("--dry-run", action="store_true", help="only print the commands")
    parser.add_argument("extra", nargs="*", help="additional hydra overrides, eg: agent.batch_size=512")
    args = parser.parse_args(argv)

    num_runs = len(args.agents) * len(args.heldout) * len(args.seeds)
    cpus = args.cpus or cpu_launcher.available_cpus()
    cpu_mode = args.launcher == "local" or args.gpus == 0
    if args.threads_per_job is not None:
        threads: tp.Optional[int] = args.threads_per_job
    elif args.launcher == "local":
        threads = cpu_launcher.auto_threads_per_job(min(num_runs, args.workers or num_runs), cpus)
    else:
        threads = 10 if args.gpus else 4
    commands = build_commands(args.buffer, seeds=args.seeds, heldout=args.heldout, agents=args.agents,
                              task=args.task, custom_reward=args.custom_reward or None,
                              num_grad_steps=args.num_grad_steps, device=args.device,
                              output_dir=args.output_dir, extra=args.extra,
                              num_threads=threads if cpu_mode else None)
    jobs = build_jobs(commands, args.output_dir, eval_after=args.eval_after, eval_workers=threads or 1,
                      eval_args=args.eval_args)
    print(f"{len(commands)} runs ({len(args.agents)} agents x {len(args.heldout)} folds x {len(args.seeds)} seeds)")
    if args.dry_run:
        for job in jobs:
            for cmd in job.commands:
                print(" ".join(shlex.quote(c) for c in cmd))
        return
    if args.launcher == "local":
        assert threads is not None
        slots_cpus = cpus if args.workers is None else min(cpus, args.workers * threads)
        codes = cpu_launcher.run_jobs(jobs, threads=threads, cpus=slots_cpus, pin=args.pin,
                                      skip_done=not args.rerun_done, stagger_sec=args.stagger_sec)
        if not cpu_launcher.report(codes, jobs):
            raise SystemExit(1)
        return
    import submitit  # pylint: disable=import-outside-toplevel
    executor = submitit.AutoExecutor(folder=Path(args.output_dir).absolute() / ".slurm")
    mem_gb = args.mem_gb or (200 if args.gpus else 16)
    params: tp.Dict[str, tp.Any] = dict(timeout_min=args.timeout_min, slurm_partition=args.partition,
                                        cpus_per_task=threads, tasks_per_node=1, nodes=1, mem_gb=mem_gb)
    if args.gpus:
        params["gpus_per_node"] = args.gpus
    else:
        params["slurm_setup"] = [f"export {name}={threads}" for name in cpu_launcher.THREAD_ENV_VARS] + \
            ["export MUJOCO_GL=${MUJOCO_GL:-disable}"]
    executor.update_parameters(**params)
    submitted = []
    with batch_if_available(executor):
        for job in jobs:
            submitted.append(executor.submit(_run, job.commands))
    print(f"Submitted {len(submitted)} jobs to {args.partition}")


if __name__ == "__main__":
    main()
