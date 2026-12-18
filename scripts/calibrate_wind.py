# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
"""Calibrate the Ant Wind magnitude range.

Sweeps wind magnitudes (in units of the robot weight) x directions x policies and measures how much the wind changes the dynamics:
- along: xy displacement projected on the wind direction (m) over the episode
- perp: absolute displacement perpendicular to the wind (m)
- flip: fraction of steps with torso_upright < 0
- height: mean torso height (m)
Policies: zero action, half-amplitude random (random_half) and full random actions.

Usage:
    python scripts/calibrate_wind.py --steps 500 --episodes 4 --out docs/antwind_calibration.csv
"""

import argparse
import os
import sys
import time
import typing as tp
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "glfw" if sys.platform == "darwin" else "egl")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from url_benchmark import dmc  # noqa: E402
from url_benchmark.custom_dmc_tasks.wind import WindConfig, WindContext  # noqa: E402

MAGNITUDES = (0.0, 0.1, 0.25, 0.4, 0.5, 0.6, 0.75, 1.0, 1.25, 1.5)
ANGLES = tuple(range(0, 360, 45))


def run_episode(env: tp.Any, ctx: WindContext, policy: str, steps: int, rng: np.random.RandomState) -> tp.Dict[str, float]:
    env.set_context(ctx)
    env.reset()
    physics = env.physics
    start = physics.xy().copy()
    flips, heights = 0, []
    for _ in range(steps):
        if policy == "zero":
            action = np.zeros(8, dtype=np.float32)
        elif policy == "random_half":  # half-amplitude random actions: the Ant mostly stays upright
            action = rng.uniform(-0.5, 0.5, size=8).astype(np.float32)
        else:  # full random actions flip the gym Ant frequently even without wind
            action = rng.uniform(-1, 1, size=8).astype(np.float32)
        ts = env.step(action)
        flips += physics.torso_upright() < 0
        heights.append(physics.torso_height())
        if ts.last():
            break
    disp = physics.xy() - start
    direction = ctx.direction
    along = float(disp @ direction)
    perp = float(abs(disp[0] * direction[1] - disp[1] * direction[0]))
    return dict(along=along, perp=perp, disp_norm=float(np.linalg.norm(disp)),
                flip=flips / steps, height=float(np.mean(heights)))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--steps", type=int, default=500)
    parser.add_argument("--episodes", type=int, default=4)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=str, default="docs/antwind_calibration.csv")
    args = parser.parse_args()

    env = dmc.make("antwind_stand", seed=args.seed, wind=WindConfig(split="none"))
    rng = np.random.RandomState(args.seed)
    print(f"total mass {env.physics.total_mass():.3f} kg, weight {env.physics.weight():.2f} N")
    rows = []
    t0 = time.time()
    for mag in MAGNITUDES:
        for angle in ANGLES:
            for policy in ("zero", "random_half", "random"):
                for ep in range(args.episodes):
                    res = run_episode(env, WindContext(float(angle), mag), policy, args.steps, rng)
                    rows.append(dict(magnitude=mag, angle=angle, policy=policy, episode=ep, **res))
        print(f"magnitude {mag} done ({time.time() - t0:.0f}s)")
    df = pd.DataFrame(rows)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out, index=False)
    summary = df.groupby(["policy", "magnitude"])[["along", "perp", "disp_norm", "flip", "height"]].mean()
    by_angle = df[df.policy == "random_half"].groupby(["magnitude", "angle"]).along.mean().unstack()
    pd.set_option("display.width", 200)
    print(summary.round(3).to_string())
    print("\nrandom_half policy, mean displacement along wind per angle:")
    print(by_angle.round(2).to_string())
    summary.round(3).to_csv(Path(args.out).with_name(Path(args.out).stem + "_summary.csv"))


if __name__ == "__main__":
    main()
