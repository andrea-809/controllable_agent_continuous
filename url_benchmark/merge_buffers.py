# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Merges the replay buffers of several runs (eg: RND exploration shards collected in parallel
with different seeds) into a single buffer, saved as {"replay_loader": buffer}, which can be
passed as load_replay_buffer=... to train_offline / pretrain, or to export_dataset.

Usage:
    python -m url_benchmark.merge_buffers shard_*/models/latest.pt --out rnd_merged.pt
"""

import argparse
import collections
import logging
import typing as tp
from pathlib import Path

import numpy as np
import torch

from url_benchmark.in_memory_replay_buffer import ReplayBuffer

logger = logging.getLogger(__name__)


def _load_buffer(path: Path) -> ReplayBuffer:
    with path.open("rb") as f:
        payload = torch.load(f, weights_only=False)
    buffer = payload["replay_loader"] if isinstance(payload, dict) else payload
    if not isinstance(buffer, ReplayBuffer):
        raise TypeError(f"No ReplayBuffer in {path} (got {type(buffer)})")
    return buffer


def merge(buffers: tp.Sequence[ReplayBuffer]) -> ReplayBuffer:
    """Concatenates the stored episodes of the buffers (in order). Only the fields present in all
    buffers are kept (eg: agent specific meta such as "z" may be dropped).
    """
    buffers = [b for b in buffers if len(b)]
    if not buffers:
        raise ValueError("Nothing to merge: all buffers are empty")
    names = set(buffers[0]._storage)  # pylint: disable=protected-access
    for b in buffers[1:]:
        names &= set(b._storage)  # pylint: disable=protected-access
    dropped = set().union(*(set(b._storage) for b in buffers)) - names  # pylint: disable=protected-access
    if dropped:
        logger.warning(f"Dropping fields not stored in all buffers: {sorted(dropped)}")
    total = sum(len(b) for b in buffers)
    first = buffers[0]
    out = ReplayBuffer(max_episodes=total, discount=first._discount, future=first._future,  # pylint: disable=protected-access
                       max_episode_length=getattr(first, "_max_episode_length", None))
    out._storage = collections.defaultdict()  # pylint: disable=protected-access
    for name in sorted(names):
        shapes = {b._storage[name].shape[1:] for b in buffers}  # pylint: disable=protected-access
        if len(shapes) > 1:
            raise ValueError(f"Field {name!r} has different per-episode shapes across buffers: {shapes}")
        out._storage[name] = np.concatenate([b._storage[name][:len(b)] for b in buffers], axis=0)  # pylint: disable=protected-access
    lengths = np.concatenate([b._episodes_length[:len(b)] for b in buffers]).astype(np.int32)  # pylint: disable=protected-access
    out._episodes_length = lengths  # pylint: disable=protected-access
    out._idx = 0  # pylint: disable=protected-access
    out._full = True  # pylint: disable=protected-access
    out._collected_episodes = total  # pylint: disable=protected-access
    out._is_fixed_episode_length = bool(lengths.min() == lengths.max())  # pylint: disable=protected-access
    return out


def merge_files(paths: tp.Sequence[tp.Union[str, Path]], out: tp.Union[str, Path]) -> ReplayBuffer:
    buffers = []
    for p in paths:
        buffer = _load_buffer(Path(p))
        logger.info(f"{p}: {len(buffer)} episodes")
        buffers.append(buffer)
    merged = merge(buffers)
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(out.name + ".tmp")
    with tmp.open("wb") as f:
        torch.save({"replay_loader": merged}, f)
    tmp.replace(out)  # atomic: never leaves a half-written buffer behind
    return merged


def main(argv: tp.Optional[tp.Sequence[str]] = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("checkpoints", nargs="+", help="checkpoints containing a replay_loader")
    parser.add_argument("--out", required=True, help="output file, eg: rnd_merged.pt")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO)
    merged = merge_files(args.checkpoints, args.out)
    msg = f"Merged {len(args.checkpoints)} buffers: {len(merged)} episodes, " \
          f"{int(merged._episodes_length.sum())} transitions -> {args.out}"  # pylint: disable=protected-access
    if merged.has_context:
        angles = np.degrees(np.arctan2(merged.episode_context()[:, 1], merged.episode_context()[:, 0])) % 360
        msg += f"\nepisodes per wind quadrant: {np.bincount((angles // 90).astype(int) % 4, minlength=4).tolist()}"
    print(msg)


if __name__ == "__main__":
    main()
