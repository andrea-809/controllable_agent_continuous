# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
"""Wind contexts for the Ant Wind domain.

A wind context is a (direction, magnitude) pair. The direction is an angle in degrees in the
world frame (0 = +x, 90 = +y), the magnitude is expressed in units of the robot weight
(force = magnitude * total_mass * g).

Train/test splits are pure data: each split maps a phase ("train" / "test") to a list of
angle x magnitude boxes. New splits can be registered in WIND_SPLITS without touching any
other code.
"""

import dataclasses
import typing as tp

import numpy as np

CONTEXT_DIM = 3
# Default training magnitude range in units of robot weight, chosen from
# scripts/calibrate_wind.py (see docs/antwind_calibration.md).
DEFAULT_MAGNITUDE_RANGE: tp.Tuple[float, float] = (0.1, 0.4)


@dataclasses.dataclass(frozen=True)
class Box:
    """Angle x magnitude box. Angle interval is half-open [lo, hi) in degrees within [0, 360],
    magnitude interval is closed [lo, hi]."""
    angle_deg: tp.Tuple[float, float]
    magnitude: tp.Tuple[float, float]

    @property
    def width(self) -> float:
        return float(self.angle_deg[1] - self.angle_deg[0])

    def contains(self, angle_deg: float, magnitude: float) -> bool:
        a = float(angle_deg) % 360.0
        lo, hi = self.angle_deg
        mlo, mhi = self.magnitude
        return lo <= a < hi and mlo - 1e-9 <= magnitude <= mhi + 1e-9


@dataclasses.dataclass(frozen=True)
class WindContext:
    angle_deg: float
    magnitude: float

    def as_array(self) -> np.ndarray:
        theta = np.deg2rad(self.angle_deg)
        w = self.magnitude
        return np.array([w * np.cos(theta), w * np.sin(theta), w], dtype=np.float32)

    @property
    def direction(self) -> np.ndarray:
        theta = np.deg2rad(self.angle_deg)
        return np.array([np.cos(theta), np.sin(theta)])


@dataclasses.dataclass
class WindConfig:
    split: str = "quadrant_holdout_3"     # key of WIND_SPLITS
    phase: str = "train"                  # train | test | all
    mode: str = "per_episode"             # per_episode | fixed
    angle_deg: float = 0.0                # used when mode == fixed
    magnitude: float = 0.0                # used when mode == fixed
    magnitude_range: tp.Tuple[float, float] = DEFAULT_MAGNITUDE_RANGE
    observe_wind: bool = False
    seed_offset: int = 0


SplitFn = tp.Callable[[tp.Tuple[float, float]], tp.Dict[str, tp.List[Box]]]
WIND_SPLITS: tp.Dict[str, SplitFn] = {}


def register_split(name: str) -> tp.Callable[[SplitFn], SplitFn]:
    def _register(func: SplitFn) -> SplitFn:
        if name in WIND_SPLITS:
            raise ValueError(f"Split {name} already registered")
        WIND_SPLITS[name] = func
        return func
    return _register


def _quadrant_holdout(k: int) -> SplitFn:
    def split(mag: tp.Tuple[float, float]) -> tp.Dict[str, tp.List[Box]]:
        train = [Box((90.0 * q, 90.0 * (q + 1)), tuple(mag)) for q in range(4) if q != k]  # type: ignore
        test = [Box((90.0 * k, 90.0 * (k + 1)), tuple(mag))]  # type: ignore
        return {"train": train, "test": test}
    return split


for _k in range(4):
    register_split(f"quadrant_holdout_{_k}")(_quadrant_holdout(_k))


@register_split("magnitude_extrap")
def _magnitude_extrap(mag: tp.Tuple[float, float]) -> tp.Dict[str, tp.List[Box]]:
    """Train on all directions within the magnitude range, test on stronger winds (up to 1.5x)."""
    lo, hi = mag
    return {"train": [Box((0.0, 360.0), (lo, hi))], "test": [Box((0.0, 360.0), (hi, 1.5 * hi))]}


@register_split("interp_hole")
def _interp_hole(mag: tp.Tuple[float, float]) -> tp.Dict[str, tp.List[Box]]:
    """Hold out a 90 degree hole centred on 180 degrees (interpolation between seen directions)."""
    m = tuple(mag)
    return {"train": [Box((0.0, 135.0), m), Box((225.0, 360.0), m)],  # type: ignore
            "test": [Box((135.0, 225.0), m)]}  # type: ignore


@register_split("none")
def _no_wind(mag: tp.Tuple[float, float]) -> tp.Dict[str, tp.List[Box]]:
    return {"train": [Box((0.0, 360.0), (0.0, 0.0))], "test": [Box((0.0, 360.0), (0.0, 0.0))]}


def quadrant_of(angle_deg: float) -> int:
    """Quadrant k such that angle in [90k, 90(k+1)) (angle taken modulo 360)."""
    return int((float(angle_deg) % 360.0) // 90.0) % 4


def get_boxes(cfg: WindConfig, phase: tp.Optional[str] = None) -> tp.List[Box]:
    phase = cfg.phase if phase is None else phase
    if cfg.split not in WIND_SPLITS:
        raise ValueError(f"Unknown wind split {cfg.split!r}, available: {sorted(WIND_SPLITS)}")
    boxes = WIND_SPLITS[cfg.split](tuple(cfg.magnitude_range))  # type: ignore
    if phase == "all":
        return boxes["train"] + boxes["test"]
    if phase not in boxes:
        raise ValueError(f"Unknown phase {phase!r} (train | test | all)")
    return boxes[phase]


class ContextSampler:
    """Samples wind contexts according to a WindConfig, with its own random state."""

    def __init__(self, cfg: WindConfig, seed: tp.Optional[int] = None) -> None:
        if cfg.mode not in ("per_episode", "fixed"):
            raise ValueError(f"Unknown wind mode {cfg.mode!r}")
        self.cfg = cfg
        self._boxes = get_boxes(cfg)
        seed = None if seed is None else (int(seed) + int(cfg.seed_offset)) % (2 ** 32)
        self._rng = np.random.RandomState(seed)

    def sample(self) -> WindContext:
        if self.cfg.mode == "fixed":
            return WindContext(float(self.cfg.angle_deg) % 360.0, float(self.cfg.magnitude))
        widths = np.array([b.width for b in self._boxes], dtype=np.float64)
        box = self._boxes[self._rng.choice(len(self._boxes), p=widths / widths.sum())]
        angle = self._rng.uniform(*box.angle_deg)
        magnitude = self._rng.uniform(*box.magnitude) if box.magnitude[1] > box.magnitude[0] else box.magnitude[0]
        return WindContext(float(angle) % 360.0, float(magnitude))

    def contains(self, ctx: WindContext, phase: str) -> bool:
        return any(b.contains(ctx.angle_deg, ctx.magnitude) for b in get_boxes(self.cfg, phase))
