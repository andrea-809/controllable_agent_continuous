# Ant Wind: wind magnitude calibration

Generated with `python scripts/calibrate_wind.py --steps 500 --episodes 4` (seed 0, ~75 s on an Apple Silicon Mac).
Raw data: [antwind_calibration.csv](antwind_calibration.csv), summary: [antwind_calibration_summary.csv](antwind_calibration_summary.csv).

## Setup

- Robot: gym Ant (`url_benchmark/custom_dmc_tasks/ant.xml`), total mass **0.911 kg**, weight **8.94 N**.
- Wind: constant world-frame force `magnitude × weight` on the torso, 8 directions (every 45°).
- Episodes: 500 control steps (25 s simulated), 4 episodes per (magnitude, direction, policy).
- Policies: `zero` (no action), `random_half` (uniform in [-0.5, 0.5]), `random` (uniform in [-1, 1]).
- Metrics (means over directions and episodes): displacement along the wind (`along`, m), perpendicular drift
  (`perp`, m), fraction of steps upside down (`flip`), mean torso height (`height`, m).

## Results

| magnitude (× weight) | zero: along | zero: flip | random_half: along | random_half: flip | random: along | random: flip | random: height |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.00 | 0.01 | 0.00 | -0.36 (‖d‖=2.1) | 0.06 | 1.0 (‖d‖=2.8) | 0.71 | 0.41 |
| 0.10 | 0.14 | 0.00 | 5.3 | 0.12 | 3.4 | 0.79 | 0.39 |
| 0.25 | 0.37 | 0.00 | 12.4 | 0.28 | 9.4 | 0.80 | 0.39 |
| 0.40 | 0.54 | 0.00 | 15.4 | 0.58 | 20.4 | 0.81 | 0.42 |
| 0.50 | 0.67 | 0.00 | 17.8 | 0.76 | 32.8 | 0.82 | 0.47 |
| 0.60 | 0.99 | 0.00 | 37.0 | 0.77 | 70.1 | 0.82 | 0.60 |
| 0.75 | 13.9 | 0.06 | 202 | 0.65 | 304 | 0.65 | 1.58 |
| 1.00 | 598 | 0.55 | 873 | 0.66 | 966 | 0.60 | 4.84 |
| 1.25 | 1502 | 0.68 | 1555 | 0.70 | 1702 | 0.68 | 8.33 |
| 1.50 | 2250 | 0.73 | 2244 | 0.69 | 2306 | 0.71 | 13.5 |

Displacement along the wind is consistent across the 8 directions (see the per-angle table printed by the script);
perpendicular drift stays small (≤ 3 m up to 0.6), i.e. the force acts as intended.

## Observations

1. **Full-amplitude random actions flip the gym Ant ~70% of the time even without wind** (first flip after
   20–260 steps). This is a property of the model (0.9 kg body, gear 150), not of the wind. With half-amplitude
   random actions the flip rate without wind is 6%, so the flip metric is only informative for `random_half`.
2. **Passive robot (zero action)**: friction holds it in place up to ~0.6 × weight (< 1 m drift in 25 s).
   Above **~0.65–0.75 × weight the dynamics become degenerate**: the robot is blown away, rolls on its spherical
   torso and becomes airborne (mean height > 1.5 m, displacement of hundreds of metres).
3. **Moving robot**: as soon as feet leave the ground the wind matters a lot: at 0.1 × weight, the drift along the
   wind of a half-amplitude random policy is already 2.5× the no-wind displacement norm; at 0.25 it is 6×.
   Wind also makes the moving Ant flip more often (6% → 28% → 58% at 0, 0.25, 0.4).

## Chosen default: `magnitude_range = (0.1, 0.4)` × weight

- Every training wind clearly changes the dynamics of a moving Ant (≥ 2.5× the no-wind random displacement).
- The regime stays physical: a passive Ant is not blown away, no rolling/airborne behaviour (which starts
  around 0.65), so returns are not dominated by degenerate physics.
- Leaves headroom for the `magnitude_extrap` split, whose test range is `(0.4, 0.6)` (1.5 × upper bound), still
  below the degenerate regime.
- Trade-off: at the upper end a random-like policy spends a lot of time flipped, so exploration data in strong winds
  contains more flipped states. If this hurts learning, lower the upper bound to 0.3 via
  `WindConfig.magnitude_range`.
