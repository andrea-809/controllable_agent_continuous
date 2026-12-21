# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Parallel collection of the Ant Wind exploration dataset on a multi-core CPU machine.

One RND run collecting 5M frames is sequential (one update every 2 env steps), which takes days
on CPU. Instead, ``--shards`` independent RND explorers (different seeds, winds from all four
quadrants) each collect ``--frames / --shards`` frames in parallel, and their replay buffers are
merged into one file used by every fold of the sweep (sweep_antwind.py --buffer ...).

Trade-off: each explorer runs for fewer steps, so its novelty bonus has less time to push it far;
the union of shards is more diverse across seeds. Keep shards x frames constant to compare.

Examples:
    python -m controllable_agent.collect_antwind --frames 5000000 --shards 32 --output-dir exp_collect --dry-run
    python -m controllable_agent.collect_antwind --frames 5000000 --shards 32 --output-dir exp_collect
    # then: python -m controllable_agent.sweep_antwind --buffer exp_collect/rnd_merged.pt ...
"""

import argparse
import math
import shlex
import typing as tp
from pathlib import Path

from controllable_agent import cpu_launcher

EPISODE_LENGTH = 1000  # antwind: 50 s at 0.05 s per control step, no early termination


def build_jobs(
    output_dir: tp.Union[str, Path],
    frames: int = 5_000_000,
    shards: int = 16,
    first_seed: int = 1,
    threads: int = 1,
    agent: str = "rnd",
    task: str = "antwind_stand",
    extra: tp.Sequence[str] = (),
) -> tp.List[cpu_launcher.Job]:
    """One pretrain job per shard, collecting winds from all quadrants (train_phase=all)"""
    out = Path(output_dir).absolute()
    per_shard = int(math.ceil(frames / shards / EPISODE_LENGTH)) * EPISODE_LENGTH
    jobs = []
    for k in range(shards):
        seed = first_seed + k
        run_dir = out / f"shard_seed{seed}"
        overrides = [
            f"agent={agent}",
            f"task={task}",
            "wind.train_phase=all",
            f"seed={seed}",
            # +10 so that the last episode is completed and stored
            f"num_train_frames={per_shard + 10}",
            f"replay_buffer_episodes={per_shard // EPISODE_LENGTH + 1}",
            "device=cpu",
            f"num_threads={threads}",
            # the periodic eval of an exploration agent is not informative: only at the end
            f"eval_every_frames={per_shard + 10}",
            "final_tests=0",
            "snapshot_at=[]",  # each snapshot would hold the whole buffer
            f"checkpoint_every={max(EPISODE_LENGTH, (per_shard // 5) // EPISODE_LENGTH * EPISODE_LENGTH)}",
            f"hydra.run.dir={run_dir}",
        ]
        overrides.extend(extra)
        jobs.append(cpu_launcher.Job(name=run_dir.name, log_dir=out / "logs",
                                     commands=[cpu_launcher.python_module("url_benchmark.pretrain", *overrides)]))
    return jobs


def shard_checkpoints(jobs: tp.Sequence[cpu_launcher.Job]) -> tp.List[Path]:
    paths = []
    for job in jobs:
        run_dir = next(Path(x.split("=", 1)[1]) for x in job.commands[0] if x.startswith("hydra.run.dir="))
        paths.append(run_dir / "models" / "latest.pt")
    return paths


def main(argv: tp.Optional[tp.Sequence[str]] = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--frames", type=int, default=5_000_000, help="total frames over all shards")
    parser.add_argument("--shards", type=int, default=None, help="parallel explorers (default: one per slot)")
    parser.add_argument("--first-seed", type=int, default=1)
    parser.add_argument("--agent", default="rnd")
    parser.add_argument("--task", default="antwind_stand")
    parser.add_argument("--output-dir", default="exp_collect_antwind")
    parser.add_argument("--cpus", type=int, default=None, help="cores to use (default: all available)")
    parser.add_argument("--threads-per-job", type=int, default=1)
    parser.add_argument("--pin", action="store_true", help="pin each job to its cores (Linux)")
    parser.add_argument("--no-merge", action="store_true")
    parser.add_argument("--dry-run", action="store_true", help="only print the commands")
    parser.add_argument("extra", nargs="*", help="additional hydra overrides for every shard")
    args = parser.parse_args(argv)

    cpus = args.cpus or cpu_launcher.available_cpus()
    shards = args.shards or max(1, cpus // args.threads_per_job)
    jobs = build_jobs(args.output_dir, frames=args.frames, shards=shards, first_seed=args.first_seed,
                      threads=args.threads_per_job, agent=args.agent, task=args.task, extra=args.extra)
    merged = Path(args.output_dir).absolute() / f"{args.agent}_merged.pt"
    merge_cmd = cpu_launcher.python_module("url_benchmark.merge_buffers", *map(str, shard_checkpoints(jobs)),
                                           "--out", str(merged))
    print(f"{shards} shards x {args.frames // shards} frames, {args.threads_per_job} thread(s) each, {cpus} cpus")
    if args.dry_run:
        for job in jobs:
            print(" ".join(shlex.quote(c) for c in job.commands[0]))
        print(" ".join(shlex.quote(c) for c in merge_cmd))
        return
    codes = cpu_launcher.run_jobs(jobs, threads=args.threads_per_job, cpus=cpus, pin=args.pin)
    ok = cpu_launcher.report(codes, jobs)
    if args.no_merge:
        return
    if not ok:
        raise SystemExit("Some shards failed, not merging (relaunch the same command to resume them)")
    print("Merging:", " ".join(shlex.quote(c) for c in merge_cmd), flush=True)
    cpu_launcher.subprocess.check_call(merge_cmd, cwd=str(cpu_launcher.ROOT))
    print(f"Exploration dataset: {merged}")


if __name__ == "__main__":
    main()
