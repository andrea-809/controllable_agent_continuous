# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Runs many independent jobs on one multi-core CPU machine (no GPU).

FB / RND updates are small dense networks: one run does not scale well beyond a few threads,
so the fastest way to use a large CPU server is to run many jobs side by side, each with a
small fixed number of threads (see scripts/bench_cpu.py to choose it on your machine).

Each job:
- gets ``threads`` cores ("slot"); at most ``cpus // threads`` jobs run at the same time,
- sees OMP/MKL/OPENBLAS_NUM_THREADS=threads (and ``num_threads=threads`` should be in its overrides),
- runs with MUJOCO_GL=disable unless MUJOCO_GL is already set (headless servers often have no EGL),
- can be pinned to the cores of its slot (Linux only, ``pin=True``),
- writes its stdout/stderr to ``<log_dir>/<name>.log``,
- is a sequence of commands run one after the other (eg: train, then evaluate), stopping at the
  first failure; a ``.done`` marker is written on success, so a relaunch skips finished jobs.
Interrupted runs resume from their own models/latest.pt (BaseWorkspace reloads it).
"""

import dataclasses
import os
import queue
import shlex
import subprocess
import sys
import threading
import time
import typing as tp
from pathlib import Path

ROOT = Path(__file__).absolute().parents[1]
THREAD_ENV_VARS = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                   "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS")


@dataclasses.dataclass
class Job:
    name: str
    commands: tp.List[tp.List[str]]
    log_dir: Path

    @property
    def log_file(self) -> Path:
        return self.log_dir / f"{self.name}.log"

    @property
    def done_file(self) -> Path:
        return self.log_dir / f"{self.name}.done"

    def is_done(self) -> bool:
        return self.done_file.exists()


def available_cpus() -> int:
    """Number of cores this process may use (respects taskset / cgroup cpusets on Linux)"""
    if hasattr(os, "sched_getaffinity"):
        return len(os.sched_getaffinity(0))  # type: ignore
    return os.cpu_count() or 1


def auto_threads_per_job(num_jobs: int, cpus: int, max_threads: int = 4) -> int:
    """Throughput is best with 1 thread per job when jobs >= cores; otherwise spread the free
    cores over the jobs, capped since single-run scaling flattens after a few threads.
    """
    return max(1, min(max_threads, cpus // max(1, num_jobs)))


def job_env(threads: int, base: tp.Optional[tp.Mapping[str, str]] = None) -> tp.Dict[str, str]:
    env = dict(os.environ if base is None else base)
    for name in THREAD_ENV_VARS:
        env[name] = str(threads)
    env.setdefault("MUJOCO_GL", "disable")
    env.setdefault("PYTHONUNBUFFERED", "1")
    return env


def slot_cores(slot: int, threads: int, cores: tp.Sequence[int]) -> tp.List[int]:
    return list(cores[slot * threads: (slot + 1) * threads])


def _run_job(job: Job, threads: int, cores: tp.Optional[tp.List[int]], cwd: Path) -> int:
    job.log_dir.mkdir(parents=True, exist_ok=True)
    env = job_env(threads)
    preexec: tp.Optional[tp.Callable[[], None]] = None
    if cores and hasattr(os, "sched_setaffinity"):
        def preexec() -> None:
            os.sched_setaffinity(0, cores)  # type: ignore
    code = 0
    with job.log_file.open("a") as log:
        for cmd in job.commands:
            log.write(f"\n### {time.strftime('%Y-%m-%d %H:%M:%S')} threads={threads} cores={cores}\n")
            log.write("### " + " ".join(shlex.quote(c) for c in cmd) + "\n")
            log.flush()
            code = subprocess.call(cmd, cwd=str(cwd), env=env, stdout=log, stderr=subprocess.STDOUT,
                                   preexec_fn=preexec)  # pylint: disable=subprocess-popen-preexec-fn
            if code:
                log.write(f"### FAILED with exit code {code}\n")
                break
    if not code:
        job.done_file.write_text(time.strftime("%Y-%m-%d %H:%M:%S\n"))
    return code


def run_jobs(
    jobs: tp.Sequence[Job],
    threads: int = 1,
    cpus: tp.Optional[int] = None,
    pin: bool = False,
    skip_done: bool = True,
    cwd: Path = ROOT,
    verbose: bool = True,
    stagger_sec: float = 0.0,
) -> tp.Dict[str, int]:
    """Runs the jobs with at most cpus // threads of them at the same time.
    stagger_sec delays the first job of slot k by k * stagger_sec seconds, so that the first wave
    does not load its datasets all at once (each offline run briefly holds the full buffer and its
    filtered copy in memory).
    Returns the exit code per job name (finished jobs that were skipped count as 0).
    """
    if threads < 1:
        raise ValueError(f"threads must be >= 1, got {threads}")
    cpus = available_cpus() if cpus is None else cpus
    num_slots = max(1, cpus // threads)
    cores: tp.List[int] = sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else []  # type: ignore
    if pin and len(cores) < num_slots * threads:
        raise ValueError(f"Cannot pin {num_slots} slots x {threads} threads on {len(cores)} available cores")
    codes: tp.Dict[str, int] = {}
    todo: "queue.Queue[Job]" = queue.Queue()
    for job in jobs:
        if skip_done and job.is_done():
            codes[job.name] = 0
            if verbose:
                print(f"[skip] {job.name} (done)")
        else:
            todo.put(job)
    total = todo.qsize()
    num_slots = min(num_slots, max(1, total))
    if verbose:
        print(f"Running {total} job(s): {num_slots} at a time x {threads} thread(s) "
              f"on {cpus} cpus{' (pinned)' if pin else ''}", flush=True)
    lock = threading.Lock()
    t0 = time.time()

    def worker(slot: int) -> None:
        my_cores = slot_cores(slot, threads, cores) if pin else None
        if stagger_sec > 0:
            time.sleep(slot * stagger_sec)
        while True:
            try:
                job = todo.get_nowait()
            except queue.Empty:
                return
            if verbose:
                print(f"[start] {job.name} (slot {slot}) log: {job.log_file}", flush=True)
            code = _run_job(job, threads, my_cores, cwd)
            with lock:
                codes[job.name] = code
                if verbose:
                    status = "done" if not code else f"FAILED ({code})"
                    finished = sum(1 for n in codes if n in {j.name for j in jobs})
                    print(f"[{status}] {job.name} after {(time.time() - t0) / 60:.1f} min "
                          f"({finished}/{len(jobs)})", flush=True)

    workers = [threading.Thread(target=worker, args=(slot,), daemon=True) for slot in range(num_slots)]
    for w in workers:
        w.start()
    for w in workers:
        w.join()
    return codes


def report(codes: tp.Mapping[str, int], jobs: tp.Sequence[Job]) -> bool:
    failed = [j for j in jobs if codes.get(j.name, 1)]
    print(f"{len(jobs) - len(failed)}/{len(jobs)} jobs succeeded")
    for job in failed:
        print(f"FAILED: {job.name} (see {job.log_file})")
    return not failed


def python_module(module: str, *args: str) -> tp.List[str]:
    return [sys.executable, "-m", module] + list(args)
