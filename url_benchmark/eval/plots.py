# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
"""Plots for the wind generalization study (matplotlib, Agg backend)."""
import typing as tp
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402  # pylint: disable=wrong-import-position
import numpy as np  # noqa: E402  # pylint: disable=wrong-import-position
import pandas as pd  # noqa: E402  # pylint: disable=wrong-import-position

from .aggregate import iqm  # noqa: E402  # pylint: disable=wrong-import-position

PathLike = tp.Union[str, Path]


def _save(fig: tp.Any, out: tp.Optional[PathLike]) -> tp.Any:
    if out is not None:
        Path(out).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, bbox_inches="tight", dpi=150)
        plt.close(fig)
    return fig


def polar_return(df: pd.DataFrame, task: str, heldout_quadrant: int, value: str = "return",
                 z_source: tp.Optional[str] = None, out: tp.Optional[PathLike] = None) -> tp.Any:
    """Return vs wind angle (one line per magnitude, IQM over episodes/seeds),
    held-out quadrant shaded."""
    sub = df[df.task == task]
    if z_source is not None:
        sub = sub[sub.z_source == z_source]
    fig = plt.figure(figsize=(5, 5))
    ax = fig.add_subplot(111, projection="polar")
    lo = np.deg2rad(90 * heldout_quadrant)
    finite = sub[value][np.isfinite(sub[value])]
    rmax = float(finite.max()) if len(finite) else 1.0
    rmin = min(0.0, float(finite.min())) if len(finite) else 0.0
    ax.fill_between(np.linspace(lo, lo + np.pi / 2, 50), rmin, rmax * 1.05 if rmax > 0 else 1.0,
                    color="tab:red", alpha=0.12, label=f"held-out q{heldout_quadrant}")
    for mag, g in sub.groupby("ctx_mag"):
        agg = g.groupby("ctx_angle")[value].apply(iqm).sort_index()
        th = np.deg2rad(np.append(agg.index.to_numpy(), agg.index.to_numpy()[:1]))
        r = np.append(agg.to_numpy(), agg.to_numpy()[:1])
        ax.plot(th, r, marker="o", ms=3, label=f"w={mag:g}")
    ax.set_title(f"{task}" + (f" ({z_source})" if z_source else ""))
    ax.legend(loc="lower left", bbox_to_anchor=(1.0, 0.0), fontsize=8)
    return _save(fig, out)


def magnitude_curve(df: pd.DataFrame, task: str, value: str = "return", out: tp.Optional[PathLike] = None) -> tp.Any:
    """Return vs wind magnitude, split id / ood."""
    sub = df[df.task == task]
    fig, ax = plt.subplots(figsize=(5, 3.5))
    for split, g in sub.groupby("split"):
        agg = g.groupby("ctx_mag")[value].apply(iqm).sort_index()
        ax.plot(agg.index, agg.to_numpy(), marker="o", label=split)
    ax.set_xlabel("wind magnitude (x robot weight)")
    ax.set_ylabel(value)
    ax.set_title(task)
    ax.legend()
    return _save(fig, out)


def diag_heatmap(df: pd.DataFrame, metrics: tp.Sequence[str], out: tp.Optional[PathLike] = None) -> tp.Any:
    """Diagnostics (rows) x wind angle (columns), each row min-max normalized."""
    metrics = [m for m in metrics if m in df.columns]
    table = df.groupby("ctx_angle")[metrics].mean().T
    norm = table.sub(table.min(1), axis=0).div((table.max(1) - table.min(1)).replace(0, 1), axis=0)
    fig, ax = plt.subplots(figsize=(max(4, 0.35 * table.shape[1]), 0.5 * len(metrics) + 1.5))
    im = ax.imshow(norm.to_numpy(dtype=float), aspect="auto", cmap="viridis")
    ax.set_yticks(range(len(metrics)))
    ax.set_yticklabels(metrics)
    ax.set_xticks(range(table.shape[1]))
    ax.set_xticklabels([f"{a:g}" for a in table.columns], rotation=90, fontsize=7)
    ax.set_xlabel("wind angle (deg)")
    fig.colorbar(im, ax=ax, label="row-normalized")
    return _save(fig, out)


def id_vs_ood_bar(df: pd.DataFrame, value: str = "return", out: tp.Optional[PathLike] = None) -> tp.Any:
    """IQM per task for id / ood (and boundary) splits."""
    agg = df.groupby(["task", "split"])[value].apply(iqm).unstack("split")
    fig, ax = plt.subplots(figsize=(max(5, 1.2 * len(agg)), 3.5))
    agg.plot.bar(ax=ax)
    ax.set_ylabel(f"IQM {value}")
    ax.tick_params(axis="x", rotation=30)
    return _save(fig, out)
