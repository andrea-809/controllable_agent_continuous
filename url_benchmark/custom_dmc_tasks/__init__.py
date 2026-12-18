# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

import typing as tp
from . import cheetah
from . import walker
from . import hopper
from . import quadruped
from . import jaco
from . import point_mass_maze
from . import ant

# domain name -> module exposing make(task, task_kwargs, environment_kwargs, visualize_reward)
DOMAINS: tp.Dict[str, tp.Any] = {
    'cheetah': cheetah,
    'walker': walker,
    'hopper': hopper,
    'quadruped': quadruped,
    'point_mass_maze': point_mass_maze,
    'antwind': ant,
}


def make(domain, task,
         task_kwargs=None,
         environment_kwargs=None,
         visualize_reward: bool = False):
    if domain not in DOMAINS:
        raise ValueError(f'{domain}_{task} not found (custom domains: {sorted(DOMAINS)})')
    return DOMAINS[domain].make(task,
                                task_kwargs=task_kwargs,
                                environment_kwargs=environment_kwargs,
                                visualize_reward=visualize_reward)


def make_jaco(task, obs_type, seed) -> tp.Any:
    return jaco.make(task, obs_type, seed)
