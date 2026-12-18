# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Exports the replay buffer of a pretraining snapshot (eg: RND exploration on antwind)
as an exorl-style dataset: one npz file per episode + a dataset_meta.json file.

Usage:
    python -m url_benchmark.export_dataset <exp_dir>/models/latest.pt \
        --out datasets/antwind/rnd/buffer

The resulting folder can be read back with ReplayBuffer.load (train_offline.py with
expl_agent=rnd and replay_buffer_dir pointing to "datasets"), and is filtered per fold
at load time from the stored per-step "context" (wind) field.
"""

import argparse
import datetime
import json
import logging
import subprocess
import typing as tp
from pathlib import Path

import numpy as np
import torch

logger = logging.getLogger(__name__)

# fields stored per time step which belong to the dataset (agent meta such as "z" is dropped)
DATASET_FIELDS = ("observation", "action", "reward", "discount", "physics", "goal", "context")


def _git_sha() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=Path(__file__).parent,
                                       stderr=subprocess.DEVNULL).decode().strip()
    except Exception:  # pylint: disable=broad-except
        return "unknown"


def _load_run_config(snapshot: Path) -> tp.Dict[str, tp.Any]:
    """Loads the hydra config of the run which created the snapshot (if available)"""
    for folder in [snapshot.parent, snapshot.parent.parent]:
        fp = folder / ".hydra" / "config.yaml"
        if fp.exists():
            import omegaconf as omgcf
            return omgcf.OmegaConf.to_container(omgcf.OmegaConf.load(fp), resolve=False)  # type: ignore
    return {}


def wind_table(contexts: np.ndarray) -> tp.List[tp.Dict[str, float]]:
    """Context arrays [w cos(theta), w sin(theta), w] to angle (deg, in [0, 360)), magnitude and quadrant"""
    angles = np.degrees(np.arctan2(contexts[:, 1], contexts[:, 0])) % 360.0
    return [dict(angle_deg=float(a), magnitude=float(m), quadrant=int(a // 90) % 4)
            for a, m in zip(angles, contexts[:, 2])]


def export(snapshot: tp.Union[str, Path], out: tp.Union[str, Path], max_episodes: tp.Optional[int] = None,
           overwrite: bool = False) -> Path:
    """Exports the replay buffer of the snapshot to the out folder, returns the path to the metadata file"""
    snapshot = Path(snapshot)
    out = Path(out)
    with snapshot.open("rb") as f:
        payload = torch.load(f, weights_only=False)
    buffer = payload["replay_loader"] if isinstance(payload, dict) else payload
    num = len(buffer)
    if max_episodes is not None:
        num = min(num, max_episodes)
    if not num:
        raise RuntimeError(f"No episode in the replay buffer of {snapshot}")
    out.mkdir(parents=True, exist_ok=True)
    if any(out.glob("*.npz")) and not overwrite:
        raise RuntimeError(f"{out} already contains npz files (use --overwrite)")
    for fp in out.glob("*.npz"):
        fp.unlink()
    storage = buffer._storage  # pylint: disable=protected-access
    lengths = buffer._episodes_length[:num]  # pylint: disable=protected-access
    has_context = "context" in storage
    contexts = np.array(storage["context"][:num, 1]) if has_context else None
    table = wind_table(contexts) if contexts is not None else [{} for _ in range(num)]
    episodes = []
    for idx in range(num):
        length = int(lengths[idx])
        episode = {name: np.array(storage[name][idx, :length + 1]) for name in DATASET_FIELDS if name in storage}
        fname = f"episode_{idx:06d}_{length}.npz"
        np.savez_compressed(out / fname, **episode)
        episodes.append(dict(file=fname, length=length, **table[idx]))
    cfg = _load_run_config(snapshot)
    agent_cfg = cfg.get("agent", {}) if isinstance(cfg.get("agent", {}), dict) else {}
    meta = dict(
        created=datetime.datetime.now().isoformat(),
        git_sha=_git_sha(),
        snapshot=str(snapshot.resolve()),
        task=cfg.get("task"),
        explorer_agent=agent_cfg.get("name"),
        seed=cfg.get("seed"),
        wind=cfg.get("wind"),
        num_episodes=num,
        num_transitions=int(lengths.sum()),
        fields=sorted(name for name in DATASET_FIELDS if name in storage),
        has_context=has_context,
        episodes_per_quadrant=(np.bincount([e["quadrant"] for e in table], minlength=4).tolist()
                               if has_context else None),
        episodes=episodes,
    )
    meta_fp = out / "dataset_meta.json"
    with meta_fp.open("w") as f:
        json.dump(meta, f, indent=1)
    logger.info(f"Exported {num} episodes to {out}")
    return meta_fp


def main(argv: tp.Optional[tp.Sequence[str]] = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("snapshot", help="path to a pretraining checkpoint containing a replay_loader")
    parser.add_argument("--out", required=True, help="output folder, eg: datasets/antwind/rnd/buffer")
    parser.add_argument("--max-episodes", type=int, default=None)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO)
    fp = export(args.snapshot, args.out, max_episodes=args.max_episodes, overwrite=args.overwrite)
    print(f"Dataset metadata written to {fp}")


if __name__ == "__main__":
    main()
