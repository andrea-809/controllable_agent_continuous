# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
"""Task names -> reward objects. Rewards are computed from the physics state only (never the wind),
so relabelling stored transitions with ``from_physics`` remains valid under any wind."""
import re
import typing as tp

import numpy as np

# default Ant Wind evaluation tasks (env-registered in custom_dmc_tasks / goals.py)
ANTWIND_TASKS: tp.Tuple[str, ...] = (
    "antwind_stand", "antwind_stay",
    "antwind_run0", "antwind_run90", "antwind_run180", "antwind_run270",
)

_DIR_RE = re.compile(r"run(\d+(?:\.\d+)?)$")
_VEL_RE = re.compile(r"vel(-?\d+(?:\.\d+)?)_(-?\d+(?:\.\d+)?)$")


class Reward(tp.Protocol):  # type: ignore[misc]
    def from_env(self, env: tp.Any) -> float: ...

    def from_physics(self, physics: np.ndarray) -> float: ...


def make_task(name: str, seed: tp.Optional[int] = None) -> tp.Any:
    """Reward object with ``from_env(env)`` and ``from_physics(state)`` (see url_benchmark.goals.BaseReward)."""
    from url_benchmark import goals  # pylint: disable=import-outside-toplevel
    return goals.get_reward_function(name, seed)


def make_tasks(names: tp.Iterable[str]) -> tp.Dict[str, tp.Any]:
    return {n: make_task(n) for n in names}


def task_direction_deg(name: str) -> tp.Optional[float]:
    """Desired world-frame motion direction for directional tasks (run{deg}, vel{vx}_{vy}), else None."""
    m = _DIR_RE.search(name)
    if m is not None:
        return float(m.group(1)) % 360.0
    m = _VEL_RE.search(name)
    if m is not None:
        vx, vy = float(m.group(1)), float(m.group(2))
        if vx == 0 and vy == 0:
            return None
        return float(np.rad2deg(np.arctan2(vy, vx)) % 360.0)
    return None
