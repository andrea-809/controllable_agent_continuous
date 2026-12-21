# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
"""Context-aware zero-shot evaluation protocol.

Library:
    df = evaluate(agent, env_factory, contexts, tasks, z_sources, n_episodes, seed, replay_loader)

CLI (key=value arguments, no hydra):
    python -m url_benchmark.eval.runner snapshot=<path/to/snapshot.pt> heldout_quadrant=3 \
        tasks=antwind_stand,antwind_run0 z_sources=train_mix,test_wind step_deg=45 magnitudes=0.1,0.25,0.4 \
        n_episodes=1 max_steps=1000 out_dir=eval_out workers=8

workers=N evaluates the wind contexts in N processes (1 CPU thread each). Every context uses its
own freshly created env and its own random seeds, so results do not depend on N.
"""
import dataclasses
import functools
import math
import multiprocessing
import pickle
import sys
import time
import typing as tp
from concurrent import futures
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from . import diagnostics as diag
from .contexts import EvalContext, make_quadrant_split
from .protocols import FBAdapter
from .rollout import default_probe, rollout
from .tasks import make_task, task_direction_deg
from .zinfer import ZResult, collect_test_buffer, infer_z, sample_labelled

# long-format schema: one row per (context, task, z_source, episode)
COLUMNS: tp.Tuple[str, ...] = (
    # run identification
    "agent", "agent_ckpt", "seed", "train_frames", "wind_in_obs", "privileged_context", "heldout_quadrant",
    # context
    "ctx_angle", "ctx_mag", "ctx_quadrant", "split", "ctx_tag",
    # task / z
    "task", "z_source", "episode",
    # returns
    "return", "disc_return", "norm_return", "ep_len",
    # behavior
    "heading_err", "progress_v", "drift_v", "displacement", "upright_frac",
    # value estimation (per context x task x z_source, repeated over episodes)
    "q_mc_bias", "q_mc_relmae", "q_mc_corr", "q_mc_relmae_scaled", "z_raw_norm", "z_cos_trainmix", "oracle_score",
    # representation / Bellman diagnostics (per context, repeated)
    "fb_offdiag", "fb_diag", "fb_offdiag_train", "fb_diag_train", "orth_l2", "cov_cond",
    "b_mmd", "b_mean_shift", "b_cov_shift", "b_mahalanobis_ratio",
)

CTX_DIAG_COLUMNS = ("fb_offdiag", "fb_diag", "orth_l2", "cov_cond", "b_mmd", "b_mean_shift", "b_cov_shift",
                    "b_mahalanobis_ratio")


def _as_adapter(agent: tp.Any, privileged_context: bool) -> FBAdapter:
    if isinstance(agent, FBAdapter):
        return agent
    return FBAdapter(agent, privileged_context=privileged_context)


def _agent_context(adapter: FBAdapter, context: tp.Optional[np.ndarray]) -> tp.Optional[np.ndarray]:
    """Context to feed to the agent's networks: only for context-aware agents evaluated with the
    privileged (true) context, as in FBAdapter"""
    return context if adapter.uses_context and adapter.privileged_context else None


def _subsample(n: int, k: int, rng: np.random.RandomState) -> np.ndarray:
    return np.arange(n) if n <= k else rng.choice(n, k, replace=False)


@dataclasses.dataclass
class _ContextJob:
    """Everything needed to evaluate one context (shared by all contexts, sent once to each worker)"""
    adapter: FBAdapter
    env_factory: tp.Callable[[], tp.Any]
    task_objs: tp.Dict[str, tp.Any]
    z_sources: tp.Tuple[str, ...]
    z_cache: tp.Dict[tp.Tuple[str, str], ZResult]
    ref_B: tp.Optional[torch.Tensor]
    train_diag: tp.Dict[str, float]
    base: tp.Dict[str, tp.Any]
    n_episodes: int
    gamma: float
    max_steps: tp.Optional[int]
    diagnostics: bool
    test_buffer_steps: int
    diag_batch_size: int
    oracle_kwargs: tp.Optional[tp.Dict[str, tp.Any]]
    probe: tp.Callable[[tp.Any], tp.Dict[str, np.ndarray]]
    seed: int
    verbose: bool
    t0: float


def _eval_context(job: _ContextJob, ci: int, ctx: EvalContext
                  ) -> tp.Tuple[tp.List[tp.Dict[str, tp.Any]], tp.Dict[str, tp.Any]]:
    """Evaluates all tasks x z_sources under one context. Uses a fresh env and seeds derived from
    (seed, ci) only, so that the result does not depend on which process runs it, or in which order.
    """
    (adapter, env_factory, task_objs, z_sources, z_cache, ref_B, train_diag, base, n_episodes, gamma, max_steps,
     diagnostics, test_buffer_steps, diag_batch_size, oracle_kwargs, probe, seed, verbose, t0) = (
        getattr(job, f.name) for f in dataclasses.fields(job))
    env = env_factory()
    rng = np.random.RandomState([seed, ci])
    torch.manual_seed(seed + ci)
    rows: tp.List[tp.Dict[str, tp.Any]] = []
    ctx_info = dict(ctx_angle=ctx.angle_deg, ctx_mag=ctx.magnitude, ctx_quadrant=ctx.quadrant,
                    split=ctx.split, ctx_tag=ctx.tag)
    ctx_diag: tp.Dict[str, float] = {}
    test_buffer = None
    if diagnostics or "test_wind" in z_sources:
        test_buffer = collect_test_buffer(env, ctx, test_buffer_steps, task_objs,
                                          rng=np.random.RandomState(seed + 1000 + ci), probe=probe)
    if diagnostics and test_buffer is not None:
        idx = _subsample(len(test_buffer), diag_batch_size, rng)
        torch.manual_seed(seed)
        test_ctx = _agent_context(adapter, test_buffer.context)
        d = diag.fb_loss_eval(adapter, test_buffer.obs[idx], test_buffer.action[idx],
                              np.full(len(idx), gamma, np.float32), test_buffer.next_obs[idx],
                              None if test_buffer.next_goal is None else test_buffer.next_goal[idx],
                              context=None if test_ctx is None else test_ctx[idx])
        ctx_diag.update(fb_offdiag=d["fb_offdiag"], fb_diag=d["fb_diag"])
        B_test = adapter.B(test_buffer.goal(), test_buffer.context)
        o = diag.orthonormality(B_test)
        ctx_diag.update(orth_l2=o["orth_l2"], cov_cond=o["cov_cond"])
        if ref_B is not None:
            ctx_diag.update(diag.embedding_shift(ref_B, B_test))
    ctx_diag.update(train_diag)
    ctx_row = {**base, **ctx_info, **ctx_diag}

    for name, obj in task_objs.items():
        direction = task_direction_deg(name)
        for zs in z_sources:
            if (name, zs) in z_cache:
                zres = z_cache[(name, zs)]
            else:
                init = z_cache.get((name, "train_mix"))
                okw = dict(oracle_kwargs or {})
                if zs == "oracle_z" and init is not None:
                    okw.setdefault("init_z", init.z)
                zres = infer_z(adapter, zs, task=name, task_reward=obj, test_buffer=test_buffer,
                               env=env, ctx=ctx, oracle_kwargs=okw, seed=seed + ci)
            records = rollout(adapter, env, ctx, obj, zres.z, n_episodes=n_episodes, gamma=gamma,
                              max_steps=max_steps, probe=probe)
            z_scale = zres.raw_norm / math.sqrt(adapter.z_dim) if np.isfinite(zres.raw_norm) else None
            qerr = diag.q_mc_error(records, gamma, z_scale=z_scale)
            tm = z_cache.get((name, "train_mix"))
            zcos = diag.z_alignment(tm.z, zres.z) if tm is not None else np.nan
            for ep, rec in enumerate(records):
                row = {**base, **ctx_info, "task": name, "z_source": zs, "episode": ep,
                       "return": rec.ret, "disc_return": rec.disc_return, "norm_return": np.nan,
                       "ep_len": len(rec), "z_raw_norm": zres.raw_norm, "z_cos_trainmix": zcos,
                       "oracle_score": zres.score}
                row.update(diag.behavior_metrics(rec, direction))
                row.update({k: qerr[k] for k in ("q_mc_bias", "q_mc_relmae", "q_mc_corr", "q_mc_relmae_scaled")})
                row.update(ctx_diag)
                rows.append(row)
            if verbose:
                print(f"[eval] {ctx.tag} {name} {zs}: return={np.mean([r.ret for r in records]):.2f} "
                      f"({time.time() - t0:.0f}s)", flush=True)
    return rows, ctx_row


_WORKER_JOB: tp.Optional[_ContextJob] = None


def _init_worker(job: _ContextJob, threads: int) -> None:
    global _WORKER_JOB  # pylint: disable=global-statement
    torch.set_num_threads(threads)
    _WORKER_JOB = job


def _worker_eval_context(indexed: tp.Tuple[int, EvalContext]
                         ) -> tp.Tuple[tp.List[tp.Dict[str, tp.Any]], tp.Dict[str, tp.Any]]:
    assert _WORKER_JOB is not None, "worker not initialized"
    return _eval_context(_WORKER_JOB, *indexed)


def evaluate(
    agent: tp.Any,
    env_factory: tp.Callable[[], tp.Any],
    contexts: tp.Sequence[EvalContext],
    tasks: tp.Union[tp.Sequence[str], tp.Mapping[str, tp.Any]],
    z_sources: tp.Sequence[str] = ("train_mix",),
    n_episodes: int = 1,
    seed: int = 0,
    replay_loader: tp.Any = None,
    *,
    heldout_quadrant: tp.Optional[int] = None,
    train_quadrants: tp.Optional[tp.Sequence[int]] = None,
    gamma: float = 0.98,
    max_steps: tp.Optional[int] = None,
    diagnostics: bool = True,
    test_buffer_steps: int = 2000,
    num_inference_samples: int = 5120,
    diag_batch_size: int = 1024,
    oracle_kwargs: tp.Optional[tp.Dict[str, tp.Any]] = None,
    privileged_context: bool = False,
    info: tp.Optional[tp.Dict[str, tp.Any]] = None,
    probe: tp.Callable[[tp.Any], tp.Dict[str, np.ndarray]] = default_probe,
    verbose: bool = False,
    workers: int = 1,
    threads_per_worker: int = 1,
) -> pd.DataFrame:
    """Runs the protocol and returns a long-format DataFrame with ``COLUMNS``
    (per-context diagnostics are also in ``df.attrs['diagnostics']``).

    agent: FBDDPGAgent-like (wrapped in FBAdapter) or an FBAdapter
    env_factory: () -> env; the env must accept ``set_context`` for contexts to be applied
    tasks: names (resolved with url_benchmark.goals.get_reward_function) or {name: reward_obj or None (env reward)}
    z_sources: subset of zinfer.Z_SOURCES ('train_mix', 'test_wind', 'oracle_z', 'random')
    train_quadrants: wind quadrants used for 'train_mix' z inference and the reference B distribution;
        defaults to all quadrants but the held-out one when the buffer stores contexts.
    workers: number of processes evaluating the contexts in parallel (spawned, ``threads_per_worker``
        torch threads each); the results are identical for any number of workers.
    """
    t0 = time.time()
    adapter = _as_adapter(agent, privileged_context)
    task_objs: tp.Dict[str, tp.Any] = dict(tasks) if isinstance(tasks, tp.Mapping) else {t: make_task(t) for t in tasks}
    rng = np.random.RandomState(seed)
    torch.manual_seed(seed)
    has_ctx_storage = replay_loader is not None and "context" in getattr(replay_loader, "_storage", {})
    if train_quadrants is None and heldout_quadrant is not None and has_ctx_storage:
        train_quadrants = [q for q in range(4) if q != heldout_quadrant]
    if not has_ctx_storage:
        train_quadrants = None
    base = dict(agent=adapter.name, agent_ckpt="", seed=seed, train_frames=np.nan, wind_in_obs=False,
                privileged_context=privileged_context, heldout_quadrant=heldout_quadrant)
    base.update(info or {})

    # reference (training winds) diagnostics
    ref_B: tp.Optional[torch.Tensor] = None
    train_diag: tp.Dict[str, float] = {}
    if diagnostics and replay_loader is not None:
        ref = sample_labelled(replay_loader, None, n=min(num_inference_samples, 4096), quadrants=train_quadrants,
                              use_goal=adapter.goal_space is not None, rng=np.random.RandomState(seed),
                              with_transitions=True)
        ref_B = adapter.B(ref.goal, ref.context)
        idx = _subsample(len(ref.goal), diag_batch_size, rng)
        torch.manual_seed(seed)
        ref_ctx = _agent_context(adapter, ref.context)
        d = diag.fb_loss_eval(adapter, ref.obs[idx], ref.action[idx], ref.discount[idx], ref.next_obs[idx],  # type: ignore
                              ref.goal[idx] if adapter.goal_space is not None else None,
                              context=None if ref_ctx is None else ref_ctx[idx])
        train_diag = {"fb_offdiag_train": d["fb_offdiag"], "fb_diag_train": d["fb_diag"]}

    # train_mix z is context independent: infer once per task
    z_cache: tp.Dict[tp.Tuple[str, str], ZResult] = {}
    if "train_mix" in z_sources:
        if replay_loader is None:
            raise ValueError("z_source 'train_mix' requires replay_loader")
        for name, obj in task_objs.items():
            z_cache[(name, "train_mix")] = infer_z(adapter, "train_mix", task=name, task_reward=obj,
                                                   replay_loader=replay_loader, train_quadrants=train_quadrants,
                                                   num_samples=num_inference_samples, seed=seed)

    job = _ContextJob(
        adapter=adapter, env_factory=env_factory, task_objs=task_objs, z_sources=tuple(z_sources), z_cache=z_cache,
        ref_B=ref_B, train_diag=train_diag, base=base, n_episodes=n_episodes, gamma=gamma, max_steps=max_steps,
        diagnostics=diagnostics, test_buffer_steps=test_buffer_steps, diag_batch_size=diag_batch_size,
        oracle_kwargs=oracle_kwargs, probe=probe, seed=seed, verbose=verbose, t0=t0)
    indexed = list(enumerate(contexts))
    workers = max(1, min(workers, len(indexed)))
    if workers == 1:
        results = [_eval_context(job, ci, ctx) for ci, ctx in indexed]
    else:
        try:
            pickle.dumps(job)
        except Exception as e:  # pylint: disable=broad-except
            raise ValueError("workers > 1 requires a picklable env_factory, tasks and probe "
                             "(module-level functions or functools.partial, no lambda)") from e
        with futures.ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn"),
                                         initializer=_init_worker, initargs=(job, threads_per_worker)) as pool:
            results = list(pool.map(_worker_eval_context, indexed))
    rows: tp.List[tp.Dict[str, tp.Any]] = [r for ctx_result, _ in results for r in ctx_result]
    ctx_rows = [ctx_row for _, ctx_row in results]
    df = pd.DataFrame(rows)
    for c in COLUMNS:
        if c not in df.columns:
            df[c] = np.nan
    extra = [c for c in df.columns if c not in COLUMNS]
    df = df[list(COLUMNS) + extra]
    df.attrs["diagnostics"] = pd.DataFrame(ctx_rows)
    return df


def write_results(df: pd.DataFrame, out_dir: tp.Union[str, Path]) -> tp.Dict[str, Path]:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    paths = {"results": out / "eval_results.csv"}
    df.to_csv(paths["results"], index=False)
    d = df.attrs.get("diagnostics")
    if isinstance(d, pd.DataFrame):
        paths["diagnostics"] = out / "eval_diagnostics.csv"
        d.to_csv(paths["diagnostics"], index=False)
    return paths


# # # CLI # # #

def _parse(argv: tp.Sequence[str]) -> tp.Dict[str, str]:
    out = {}
    for arg in argv:
        if "=" not in arg:
            raise ValueError(f"Expected key=value, got {arg!r}")
        k, v = arg.split("=", 1)
        out[k.strip()] = v.strip()
    return out


def _floats(s: str) -> tp.List[float]:
    return [float(x) for x in s.split(",") if x]


def _bool(s: str) -> bool:
    return s.lower() in ("1", "true", "yes", "y")


def load_snapshot(path: tp.Union[str, Path], device: str = "cpu") -> tp.Dict[str, tp.Any]:
    """Loads a payload saved by BaseWorkspace.save_checkpoint ({'agent', 'replay_loader', 'global_step', ...})."""
    with Path(path).open("rb") as f:
        try:
            payload = torch.load(f, map_location=device, weights_only=False)
        except TypeError:  # torch < 1.13
            f.seek(0)
            payload = torch.load(f, map_location=device)
    if not isinstance(payload, dict):  # pure replay buffer pickle
        payload = {"replay_loader": payload}
    agent = payload.get("agent")
    if agent is not None:
        agent.cfg.device = device
    return payload


def make_antwind_env(env_task: str, heldout_quadrant: int, observe_wind: bool, goal_space: tp.Optional[str],
                     seed: int) -> tp.Any:
    """Module-level (picklable) env factory for the CLI, wind forced per context through set_context"""
    from url_benchmark import dmc  # pylint: disable=import-outside-toplevel
    from url_benchmark.custom_dmc_tasks.wind import WindConfig  # pylint: disable=import-outside-toplevel
    wind = WindConfig(split=f"quadrant_holdout_{heldout_quadrant}", phase="all", observe_wind=observe_wind)
    return dmc.make(env_task, obs_type="states", seed=seed, goal_space=goal_space, wind=wind)


def main(argv: tp.Optional[tp.Sequence[str]] = None) -> pd.DataFrame:
    args = _parse(sys.argv[1:] if argv is None else argv)
    device = args.get("device", "cpu")
    threads = int(args.get("threads", 1))
    torch.set_num_threads(threads)  # z inference / diagnostics in this process; workers use threads each
    payload = load_snapshot(args["snapshot"], device=device)
    agent = payload["agent"]
    replay_loader = payload.get("replay_loader") if not _bool(args.get("no_buffer", "0")) else None
    hq = int(args.get("heldout_quadrant", 3))
    seed = int(args.get("seed", 0))
    env_task = args.get("env_task", "antwind_stand")
    observe_wind = _bool(args.get("observe_wind", "0"))
    tasks = args.get("tasks", "antwind_stand,antwind_stay,antwind_run0,antwind_run90,antwind_run180,antwind_run270").split(",")
    z_sources = args.get("z_sources", "train_mix,test_wind").split(",")
    step_deg = float(args.get("step_deg", 45))
    # default offset = half a step, so no eval angle sits exactly on a quadrant edge
    contexts = make_quadrant_split(hq, step_deg=step_deg,
                                   magnitudes=_floats(args.get("magnitudes", "0.1,0.25,0.4")),
                                   offset_deg=float(args.get("offset_deg", step_deg / 2)))

    env_factory = functools.partial(make_antwind_env, env_task=env_task, heldout_quadrant=hq,
                                    observe_wind=observe_wind, goal_space=getattr(agent.cfg, "goal_space", None),
                                    seed=seed + 12345)

    info = dict(agent_ckpt=str(args["snapshot"]), train_frames=payload.get("global_step", np.nan),
                wind_in_obs=observe_wind)
    info.update({k[len("info."):]: v for k, v in args.items() if k.startswith("info.")})
    max_steps = int(args["max_steps"]) if "max_steps" in args else None
    df = evaluate(agent, env_factory, contexts, tasks, z_sources=z_sources,
                  n_episodes=int(args.get("n_episodes", 1)), seed=seed, replay_loader=replay_loader,
                  heldout_quadrant=hq, gamma=float(args.get("gamma", 0.98)), max_steps=max_steps,
                  diagnostics=_bool(args.get("diagnostics", "1")),
                  test_buffer_steps=int(args.get("test_buffer_steps", 2000)),
                  privileged_context=_bool(args.get("privileged_context", "0")), info=info, verbose=True,
                  workers=int(args.get("workers", 1)), threads_per_worker=threads)
    out_dir = Path(args.get("out_dir", "eval_out"))
    paths = write_results(df, out_dir)
    if _bool(args.get("plots", "1")):
        from . import plots  # pylint: disable=import-outside-toplevel
        for t in tasks:
            for zs in z_sources:
                plots.polar_return(df, t, hq, z_source=zs, out=out_dir / f"polar_{t}_{zs}.png")
        plots.id_vs_ood_bar(df, out=out_dir / "id_vs_ood.png")
        diag_df = df.attrs.get("diagnostics")
        if isinstance(diag_df, pd.DataFrame) and len(diag_df):
            plots.diag_heatmap(diag_df, list(CTX_DIAG_COLUMNS), out=out_dir / "diag_heatmap.png")
    from .aggregate import id_ood_gap  # pylint: disable=import-outside-toplevel
    print(id_ood_gap(df).to_string())
    print("written:", {k: str(v) for k, v in paths.items()})
    return df


if __name__ == "__main__":
    main()
