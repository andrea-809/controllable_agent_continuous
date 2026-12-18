# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
"""Aggregation over seeds/tasks: normalization, IQM with stratified bootstrap CIs (rliable-style),
and probability of improvement between two agents."""
import typing as tp

import numpy as np
import pandas as pd
from scipy import stats


def normalize(df: pd.DataFrame, ref: pd.DataFrame, keys: tp.Sequence[str] = ("task", "ctx_angle", "ctx_mag"),
              value: str = "return", ref_col: str = "ref_return", low_col: str = "rand_return",
              out: str = "norm_return") -> pd.DataFrame:
    """norm = (value - low) / (ref - low), with ref/low given per ``keys`` in ``ref``
    (e.g. TD3 trained per (task, wind) and a random policy). A missing low column means low = 0."""
    keys = list(keys)
    cols = keys + [ref_col] + ([low_col] if low_col in ref.columns else [])
    merged = df.drop(columns=[c for c in (ref_col, low_col) if c in df.columns]).merge(ref[cols], on=keys, how="left")
    low = merged[low_col] if low_col in merged.columns else 0.0
    merged[out] = (merged[value] - low) / (merged[ref_col] - low)
    return merged


def iqm(x: tp.Sequence[float]) -> float:
    x = np.asarray(x, dtype=np.float64)
    x = x[np.isfinite(x)]
    if not x.size:
        return float("nan")
    return float(stats.trim_mean(x, 0.25))


def iqm_ci(df: pd.DataFrame, by: tp.Sequence[str], value: str = "norm_return", strata: str = "task",
           n_boot: int = 2000, ci: float = 0.95, seed: int = 0) -> pd.DataFrame:
    """IQM of ``value`` per group ``by`` with a stratified bootstrap CI (rows resampled with
    replacement inside each stratum, e.g. each task, so every task keeps its weight)."""
    rng = np.random.RandomState(seed)
    rows = []
    by = list(by)
    for key, sub in df.groupby(by, sort=True):
        key = key if isinstance(key, tuple) else (key,)
        groups = [g[value].to_numpy(np.float64) for _, g in sub.groupby(strata)] if strata in sub.columns \
            else [sub[value].to_numpy(np.float64)]
        point = iqm(np.concatenate(groups))
        boots = np.empty(n_boot)
        for b in range(n_boot):
            boots[b] = iqm(np.concatenate([g[rng.randint(0, len(g), len(g))] for g in groups]))
        lo, hi = np.nanpercentile(boots, [100 * (1 - ci) / 2, 100 * (1 + ci) / 2])
        rows.append(dict(zip(by, key), iqm=point, ci_low=float(lo), ci_high=float(hi), n=int(len(sub))))
    return pd.DataFrame(rows)


def prob_improvement(df_a: pd.DataFrame, df_b: pd.DataFrame, value: str = "norm_return",
                     strata: str = "task") -> float:
    """P(X_a > X_b) + 0.5 P(X_a = X_b), averaged over strata (Mann-Whitney, as in rliable)."""
    probs = []
    tasks = sorted(set(df_a[strata]) & set(df_b[strata])) if strata in df_a.columns else [None]
    for t in tasks:
        xa = (df_a if t is None else df_a[df_a[strata] == t])[value].to_numpy(np.float64)
        xb = (df_b if t is None else df_b[df_b[strata] == t])[value].to_numpy(np.float64)
        if not xa.size or not xb.size:
            continue
        gt = (xa[:, None] > xb[None, :]).mean()
        eq = (xa[:, None] == xb[None, :]).mean()
        probs.append(gt + 0.5 * eq)
    return float(np.mean(probs)) if probs else float("nan")


def id_ood_gap(df: pd.DataFrame, value: str = "return", by: tp.Sequence[str] = ("agent", "task", "z_source")) -> pd.DataFrame:
    """Mean value per split (id / ood / boundary) and the id - ood gap, per ``by`` group."""
    by = [b for b in by if b in df.columns]
    piv = df.groupby(by + ["split"])[value].mean().unstack("split")
    if "id" in piv.columns and "ood" in piv.columns:
        piv["gap"] = piv["id"] - piv["ood"]
        piv["ratio"] = piv["ood"] / piv["id"].where(piv["id"].abs() > 1e-12)
    return piv.reset_index()
