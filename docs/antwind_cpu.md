# Running Ant Wind on a multi-core CPU server (no GPU)

## Where the time goes

Measured on the Mac with the default network sizes (hidden 1024, batch 1024):

| Step | Cost |
|---|---|
| One FB update, 1 thread | 95 ms (115 ms before the masking fix below) |
| One FB update, 4 threads or more | about 77 ms: a single run barely scales past 2 threads |
| One simulation step (RK4, 5 substeps) | 0.15 ms |
| One action from the policy | 0.08 ms |
| Sampling a batch from the replay buffer | 0.16 ms |

The gradient updates dominate: 1M updates at about 95 ms is roughly 26 hours per run, whatever
the number of threads. So on a CPU server the gains come from:

1. **Running many runs side by side, with few threads each.** This is the main lever.
2. **Making each update cheaper without changing its results.**
3. **Running the RND data collection as parallel shards.** A single run would take days.
4. **Spreading the evaluation's wind contexts over processes.**

## What changed

| File | Change |
|---|---|
| `url_benchmark/utils.py` | `off_diagonal(x)`: takes a matrix's off-diagonal entries as a strided view instead of `x[~eye.bool()]`, which rebuilt the index list on every call. Same elements, same order, same gradients: the bit-exact FB regression test still passes. It is 7.7× faster on that operation and makes a full FB update 17% faster. Also `set_num_threads(n)`. |
| `url_benchmark/agent/fb_ddpg.py`, `eval/diagnostics.py` | Use `off_diagonal` in the FB and orthonormality losses. |
| `url_benchmark/pretrain.py` | New config field `num_threads` (default: torch's default, all cores). Applies to `pretrain`, `train_offline`, `anytrain` and `train_online`. |
| `controllable_agent/cpu_launcher.py` | A local job scheduler (details below). |
| `controllable_agent/collect_antwind.py` | Parallel RND collection: K shards with different seeds, all four quadrants, then a merge. |
| `url_benchmark/merge_buffers.py` | Concatenates several replay buffers into one file, written atomically. It keeps only the fields that all shards share. |
| `controllable_agent/sweep_antwind.py` | Uses the scheduler (`--cpus`, `--threads-per-job`, `--pin`, `--stagger-sec`). `--eval-after` runs the evaluation runner after each training run. The SLURM launcher accepts CPU-only partitions (`--gpus 0`, `--mem-gb`). |
| `url_benchmark/eval/runner.py` | `workers=N` evaluates the wind contexts in N processes. Each context gets a fresh env and seeds derived from `(seed, context index)`, so results are identical for any N (tested, including on the real Ant env). |
| `url_benchmark/goals.py` | `DmcReward` can now be pickled: it rebuilds its env from the task name. Worker processes need this. |
| `scripts/bench_cpu.py` | Measures throughput under full load on your server and recommends `--threads-per-job`. |

The scheduler in `cpu_launcher.py` works as follows:
- It splits the cores into slots of `threads` cores each, and runs one job per slot.
- Each job gets `OMP/MKL/OPENBLAS_NUM_THREADS=threads`, and `MUJOCO_GL=disable` unless you set `MUJOCO_GL` yourself.
- On Linux, `--pin` can pin each job to its own cores.
- Each job writes one log file, `logs/<run>.log`.
- A successful job leaves a `.done` marker. Relaunching the same command skips finished runs and resumes interrupted ones from their own `models/latest.pt`.

Two bugs were found and fixed along the way:
- **Evaluation failed for `context_fb`.** The diagnostics called B and the FB loss without the wind context. `fb_loss_eval` now goes through the agent's hooks and passes the context to agents that use it.
- **Headless servers.** The code defaulted to `MUJOCO_GL=egl` on Linux, which crashes at import on a server without EGL. The launcher now sets `MUJOCO_GL=disable`.

## On the server

All commands run from the repository root.

```bash
# 0. environment: CPU-only torch wheel (avoids ~2 GB of CUDA libraries)
python3 -m venv .venv && source .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements-mac.txt   # the tested pins (mujoco 2.3.0 needs Python <= 3.10)
export MUJOCO_GL=disable              # no rendering on a headless server
python -m pytest -q url_benchmark/test_utils_cpu.py url_benchmark/agent/test_fb_regression.py

# 1. measure, under full load, the time per update for 1/2/4/8 threads per run (a few minutes)
python scripts/bench_cpu.py --runs 40 --num-grad-steps 1000000

# 2. exploration dataset: one RND shard per slot, merged into exp_collect/rnd_merged.pt
python -m controllable_agent.collect_antwind --frames 5000000 --output-dir exp_collect --threads-per-job 1

# 3. sweep: 2 agents x 4 folds x 5 seeds, each run followed by its zero-shot evaluation
python -m controllable_agent.sweep_antwind --buffer exp_collect/rnd_merged.pt --device cpu \
    --launcher local --threads-per-job 1 --eval-after
```

Run steps 2 and 3 inside `tmux` or with `nohup`. Progress is printed as each job starts and
finishes, and each run's own output goes to `<output-dir>/logs/<run>.log`. If the server reboots
or a job fails, run the same command again.

**Choosing threads per run.** On the Mac, one thread per run gives the best total throughput.
Use more threads per run only when there are more cores than runs: the default is
`cpus // runs`, between 1 and 4. Measure on the server with `bench_cpu.py`; don't extrapolate
from the Mac. On Apple chips, simultaneous runs compete for one shared matrix coprocessor:
8 parallel runs each slowed from 95 to 333 ms per update. x86 server cores each have their own
vector units and should scale much better, but memory bandwidth can still limit them.

**Memory and disk.**
- The full dataset (5000 episodes) is 1.4 GB in RAM, and one fold (3 quadrants) is about 1.05 GB.
- While loading, a run briefly holds both, about 2.5 GB. `--stagger-sec 15` (the default) spaces out the starts of the first runs so these peaks don't coincide.
- Plan for about 1.2 GB of RAM per parallel run, plus the OS.
- Each run's final checkpoint includes its filtered dataset, about 1.05 GB, so the 40 runs need about 45 GB of disk.

**Parallel collection is not the same dataset as one long run.** Each RND explorer runs for
`frames / shards` steps, so its novelty bonus has less time to push it into rare states. The
union of shards is more diverse across seeds. Keep `frames` fixed when comparing runs, and
report the shard count with the dataset.

**Wall-clock estimate.** One wave of 40 runs at 1 thread each needs at least 40 cores and takes
`1M x (time per update under load)`. At the 95 ms measured on the Mac, that is about 26 h. If load
doubles the time per update, it is about 53 h. With fewer cores the runs go in several waves. The
real numbers come from step 1. To shorten the sweep you can lower `--num-grad-steps`, the number
of seeds, or `agent.batch_size`. All of these change the experiment, so decide before
comparing agents.

**Evaluation.** `--eval-after` uses one worker per thread of the run. To evaluate a snapshot on
its own with more cores:
`python -m url_benchmark.eval.runner snapshot=<run>/models/latest.pt heldout_quadrant=<q> workers=16`.
Each worker takes 3 to 4 s to start (importing torch and dm_control), so workers only pay off on
full-size evaluations. On a small evaluation (8 contexts × 3 tasks), 4 workers took 10.6 s instead
of 18.8 s.

**SLURM CPU partitions.**
`python -m controllable_agent.sweep_antwind ... --launcher slurm --partition <cpu-partition> --gpus 0 --threads-per-job 4 --mem-gb 8 --device cpu`
