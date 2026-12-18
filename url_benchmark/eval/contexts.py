# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
"""Evaluation contexts (wind angle / magnitude) and train/held-out splits."""
import dataclasses
import typing as tp

import numpy as np

SPLITS = ("id", "ood", "boundary")


@dataclasses.dataclass(frozen=True)
class EvalContext:
    angle_deg: float
    magnitude: float
    split: str  # id | ood | boundary
    tag: str = ""

    def __post_init__(self) -> None:
        if self.split not in SPLITS:
            raise ValueError(f"split must be one of {SPLITS}, got {self.split!r}")

    @property
    def quadrant(self) -> int:
        return quadrant_of(self.angle_deg)

    def to_wind(self) -> tp.Any:
        """Converts to url_benchmark.custom_dmc_tasks.wind.WindContext (imported lazily)."""
        from url_benchmark.custom_dmc_tasks.wind import WindContext  # pylint: disable=import-outside-toplevel
        return WindContext(angle_deg=float(self.angle_deg), magnitude=float(self.magnitude))

    def as_array(self) -> np.ndarray:
        """[w cos θ, w sin θ, w] (same layout as WindContext.as_array)."""
        theta = np.deg2rad(self.angle_deg)
        w = self.magnitude
        return np.array([w * np.cos(theta), w * np.sin(theta), w], dtype=np.float32)


def quadrant_of(angle_deg: float) -> int:
    """Quadrant k such that angle in [90k, 90k + 90)."""
    return int(np.floor((float(angle_deg) % 360.0) / 90.0)) % 4


def angle_from_context(context: np.ndarray) -> np.ndarray:
    """Recovers angles in degrees [0, 360) from context arrays [..., (w cos, w sin, w)]."""
    context = np.asarray(context)
    return np.rad2deg(np.arctan2(context[..., 1], context[..., 0])) % 360.0


def split_of(angle_deg: float, heldout_quadrant: int, boundary_tol: float = 1e-6) -> str:
    """'ood' inside the held-out quadrant, 'boundary' exactly on one of its edges, else 'id'.

    Angles on a held-out edge (90k or 90k + 90) are labelled 'boundary' since they are
    adjacent to both the training and the held-out distributions.
    """
    a = float(angle_deg) % 360.0
    lo = 90.0 * heldout_quadrant
    hi = (lo + 90.0) % 360.0
    for edge in (lo, hi):
        d = abs((a - edge + 180.0) % 360.0 - 180.0)
        if d <= boundary_tol:
            return "boundary"
    return "ood" if quadrant_of(a) == heldout_quadrant else "id"


def make_quadrant_split(
    heldout_quadrant: int = 3,
    step_deg: float = 15.0,
    magnitudes: tp.Sequence[float] = (0.1, 0.25, 0.4),  # calibrated train range
    offset_deg: float = 0.0,
) -> tp.List[EvalContext]:
    """Angle sweep over the full circle crossed with magnitudes, labelled id / ood / boundary.

    With offset_deg=0 the sweep includes quadrant edges (labelled 'boundary' for the held-out
    quadrant edges); use e.g. offset_deg=step_deg/2 to avoid edges.
    """
    if not 0 <= heldout_quadrant <= 3:
        raise ValueError("heldout_quadrant must be in 0..3")
    n = int(round(360.0 / step_deg))
    angles = (offset_deg + step_deg * np.arange(n)) % 360.0
    out = []
    for mag in magnitudes:
        for a in angles:
            split = split_of(a, heldout_quadrant)
            out.append(EvalContext(angle_deg=float(a), magnitude=float(mag), split=split,
                                   tag=f"q{quadrant_of(a)}_a{a:g}_m{mag:g}"))
    return out


def from_wind(wind: tp.Any, heldout_quadrant: int, tag: str = "") -> EvalContext:
    """Builds an EvalContext from a WindContext-like object (angle_deg, magnitude)."""
    a = float(wind.angle_deg)
    return EvalContext(angle_deg=a, magnitude=float(wind.magnitude),
                       split=split_of(a, heldout_quadrant), tag=tag)


def filter_split(contexts: tp.Iterable[EvalContext], *splits: str) -> tp.List[EvalContext]:
    return [c for c in contexts if c.split in splits]
