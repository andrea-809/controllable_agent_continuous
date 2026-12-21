# Ant Wind: FB under changing dynamics: implementation report

Branch `antwind-fb` (7 commits on top of `5a9950b`, 44 files, about 5.3k lines added). Nothing has been pushed.

## 1. What was built

The goal is to train the classic Forward-Backward (FB) agent on an Ant subject to wind coming from 3 of the 4 direction
quadrants, then test zero-shot on the held-out quadrant. Every layer is modular, so FB variants can be benchmarked
on the same protocol.

```
url_benchmark/
  custom_dmc_tasks/ant.xml, ant.py   Gym Ant body as a dm_control task "antwind"
  custom_dmc_tasks/wind.py           wind model, splits (train/test boxes), sampler
  dmc.py                             ContextWrapper: every time step carries the wind `context`
  goals.py                           ant_pos_vel goal space, antwind rewards
  replay_buffer.py / in_memory_...   context / next_context / future_context in batches, subset()
  pretrain.py, train_offline.py,     wind settings, per-quadrant eval, fold filtering of the buffer
  anytrain.py
  agent/fb_ddpg.py                   FB split into replaceable parts (numerically identical)
  agent/context_fb.py                sample variant: F, actor (and optionally B) conditioned on the wind
  eval/                              agent-independent evaluation and failure diagnostics
  export_dataset.py                  buffer -> per-episode npz + dataset_meta.json
controllable_agent/sweep_antwind.py  seeds × held-out quadrant × agents sweep (local / slurm / dry-run)
scripts/calibrate_wind.py            wind-strength calibration (results in docs/antwind_calibration.md)
requirements-mac.txt                 tested package set for macOS
```

### Commits

| Commit | Phase | Content |
|---|---|---|
| `2b1954a` | 0 | macOS support: only pixel observations are refused on darwin, `MUJOCO_GL=glfw` by default there, `requirements-mac.txt` |
| `7b9ddc1` | 3 | FB refactor into replaceable parts, golden regression test, `context_fb` |
| `53a6552` | 1 | Ant Wind env, wind splits, ContextWrapper, goals/rewards, calibration |
| `95fcabc` | 4 | `url_benchmark/eval/` package |
| `448a23b` | 2/5 | wind-aware replay buffer, workspace, offline folds, export, sweep |
| (last two) | — | evaluation defaults fix, this report |

## 2. Design, and the decisions behind it

### Environment (`antwind`)
- **Body:** your Gym Ant MJCF, with three changes: `coordinate="local"` removed, a torso site added, and velocimeter,
  accelerometer, gyro and subtreecom sensors added. Mass is 0.911 kg (weight 8.94 N). The physics step is 0.01 s
  (RK4), one action lasts 0.05 s, and an episode is 1000 steps with no early termination.
- **Reset:** from the `init_qpos` pose (z = 0.55, ankles at ±1 rad) plus small noise, **facing +x** with at most
  ±0.1 rad of yaw noise. The default pose would have started every ankle outside its joint limit.
- **Observation:** your choice of Gym's standard 27 dimensions (`qpos[2:]` + `qvel`). The torso quaternion, and so
  the heading, is part of it, and the root's linear velocity is in world coordinates. So the world-frame wind
  direction is meaningful to the agent even without xy. `observe_wind=True` adds (w·cos θ, w·sin θ), for 29 dims.
- **Wind:** `xfrc_applied['torso'] = w · M · g · (cos θ, sin θ, 0)`, re-applied before every step, with `w`
  measured in multiples of the robot's weight. The *context* is `[w cos θ, w sin θ, w]`. It is stored in every
  time step and in the replay buffer even when the agent doesn't observe it, so a context-aware variant can use it
  and the analysis can group results by wind.
- **Splits are data, not code** (`WIND_SPLITS`, `register_split`): `quadrant_holdout_0..3` (quadrant k covers
  [90k°, 90k+90°)), `magnitude_extrap`, `interp_hole`, `none`. Each phase can be `train`, `test` or `all`.
- **Tasks:** `antwind_stand`, `stay`, `walk`, `run`, `run{deg}`, `vel{vx}_{vy}`, `goto{x}_{y}`. All rewards
  depend only on the physics state, so relabelling stored data stays valid.

### Data regime (your choice: offline, one shared dataset)
1. Collect once with RND and the wind sampled over **all** quadrants (`wind.train_phase=all`).
2. For each fold (`wind.split=quadrant_holdout_k`), the loaded buffer is filtered to that split's training winds
   (`ReplayBuffer.subset`, which logs the episode counts per quadrant before and after).
3. Classic FB and any variant then train on **identical transitions**. The held-out episodes serve as the test
   buffer for the diagnostics.

Caveat: the explorer itself saw the held-out wind. For a strict check, add one fold collected with
`wind.train_phase=train`.

### Agent modularity
`FBDDPGAgent` keeps its name and module, so old checkpoints and `isinstance` checks still work. It is now split into
replaceable parts:
- network builders: `_make_actor`, `_make_forward`, `_make_backward`;
- representations, each taking an optional `ctx`: `forward_repr`, `backward_repr`, `actor_dist`;
- training steps: `prepare_batch` (builds an `FBBatch`, including the context), `sample_train_z`, `fb_loss`,
  `ortho_loss`, `actor_loss`;
- z inference: `infer_z`.

Classic FB ignores `ctx`. **A golden test** (`agent/test_fb_regression.py`) records the original code's outputs
for 8 configurations: losses, all network weights after updates, z inference and actions. The refactored code
reproduces them **bit for bit**. A new variant is one file:

```python
@dataclasses.dataclass
class MyFBConfig(FBDDPGAgentConfig):
    _target_: str = "url_benchmark.agent.my_fb.MyFBAgent"
    name: str = "my_fb"
cs.store(group="agent", name="my_fb", node=MyFBConfig)

class MyFBAgent(FBDDPGAgent):
    config_class = MyFBConfig
    uses_context = False            # True -> the workspace passes context=... to act / z inference
    def fb_loss(self, fbb, z, step):
        loss, info, B = super().fb_loss(fbb, z, step)
        return loss + my_term(fbb, z), info, B
```

Then add one import in `agent/__init__.py` and run with `agent=my_fb`. `context_fb.py` is a complete example.

### Evaluation (`url_benchmark/eval/`)
- **Wind contexts:** sweep over angle × magnitude, labelled `id`, `ood` or `boundary` relative to the held-out
  quadrant. Default angles sit half a step away from the edges, and default magnitudes are 0.1, 0.25 and 0.4.
- **Where z comes from**, which is how the cause of a failure is located:
  - `train_mix` is the zero-shot setting: z inferred from training-wind data.
  - `test_wind`: z inferred from data collected under the test wind.
  - `oracle_z`: a search for the z that maximises the actual return under that wind.
  - `test_wind ≈ train_mix ≪ oracle_z` means z inference / B is the bottleneck. A poor `oracle_z` means F and the
    policy can't represent a good behaviour under that wind.
- **Diagnostics:**
  - error between FB's Q-values and the Monte Carlo returns;
  - FB loss on held-out-wind data compared with training data (computed without updating the networks);
  - orthonormality of B and conditioning of its covariance;
  - how far B's embedding of states shifts between winds (MMD, mean, covariance, Mahalanobis);
  - heading error and wind drift;
  - alignment between z vectors.
- **Outputs:** long-format `eval_results.csv` and `eval_diagnostics.csv`; IQM with stratified-bootstrap confidence
  intervals and P(improvement); polar plots of return against angle with the held-out quadrant shaded.
- **During training**, the workspace also logs `q0..q3`, `heldout`, `train_quadrants` and `generalization_gap`
  in **one** CSV row per evaluation.

## 3. How to run

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements-mac.txt   # (cluster: requirements.txt)
# 1. collect the shared dataset (wind over all quadrants)
python -m url_benchmark.pretrain agent=rnd task=antwind_stand wind.train_phase=all num_train_frames=5000010
# 2. one fold: classic FB, quadrant 3 held out
python -m url_benchmark.train_offline agent=fb_ddpg task=antwind_stand \
    load_replay_buffer=<run>/models/latest.pt wind.split=quadrant_holdout_3
# 3. full sweep (2 agents × 4 folds × 5 seeds)
python -m controllable_agent.sweep_antwind --buffer <run>/models/latest.pt --launcher slurm   # or --dry-run / --launcher local
# 4. full evaluation and diagnostics of a trained snapshot
python -m url_benchmark.eval.runner snapshot=<fold>/models/latest.pt heldout_quadrant=3 \
    z_sources=train_mix,test_wind,oracle_z step_deg=15 out_dir=eval_q3
# wind calibration
python scripts/calibrate_wind.py --steps 500 --episodes 4
```

On a multi-core CPU server without a GPU, use the parallel collection, the local scheduler and the
benchmark script described in [antwind_cpu.md](antwind_cpu.md).

## 4. Results so far

As agreed, only tests and the calibration were run on the Mac. No meaningful training has been done.

### Tests
- **Full suite:** 152 passed, 1 skipped (`url_benchmark` + `controllable_agent`). Before this work, the pretraining
  tests were skipped on macOS.
- **New tests:**
  - 48 Ant Wind env tests (shapes, sampler train/test disjointness, the wind force is applied, drift follows the
    wind, the context is constant within an episode and resampled between episodes, seeding, rewards);
  - buffer context and fold-subset tests;
  - the FB golden regression test and `context_fb` smoke tests;
  - 12 evaluation tests (`fb_loss_eval` matches `update_fb` exactly without changing parameters, CKA/MMD/IQM
    against closed-form values, runner smoke test);
  - Ant Wind pretraining integration tests.
- **End-to-end smoke test** (seconds per step): RND collection with 6 episodes → buffer filtered for fold
  `quadrant_holdout_2` (logged *"keeping 4/6 episodes (per quadrant before [2,2,2,0], after [2,2,0,0])"*) →
  300 offline FB updates → `eval.runner` with plots and diagnostics. The same chain works for `context_fb` with
  `privileged_context=1`. The returns from that run are **not meaningful** (300 updates on 4 episodes) and only
  show that the pipeline produces every output.

### Wind calibration (docs/antwind_calibration.md)

| w (× weight) | passive Ant: drift along wind | half-strength random policy: drift along wind | time flipped (half-strength random) |
|---:|---:|---:|---:|
| 0 | 0.0 m | (‖d‖ = 2.1 m, no wind) | 6 % |
| 0.1 | 0.1 m | 5.3 m | 12 % |
| 0.25 | 0.4 m | 12.4 m | 28 % |
| 0.4 | 0.5 m | 15.4 m | 58 % |
| 0.75 | 13.9 m | 202 m | 65 % (airborne) |

What stands out:
1. **The XML-based prediction that 0.1–0.4 × weight would be too weak was wrong for a *moving* Ant.** Friction
   holds a passive Ant up to about 0.6 × weight, but once the feet leave the ground even 0.1 × weight more than
   doubles the drift. The chosen default **`magnitude_range = (0.1, 0.4)`** changes the dynamics clearly and stays
   below the degenerate regime (≥ 0.65–0.75: blown away, rolling, airborne).
2. **Full-strength random actions flip the Gym Ant about 70 % of the time even without wind**, which is a property
   of the model (0.9 kg body, gear 150). Expect many flipped states in exploration data, and more in strong wind.
   If that hurts FB, lower the upper bound to 0.3 (`wind.magnitude_range`), or consider an optional flip reset
   during collection.

## 5. Problems found and fixed along the way
- `dmc.make` refused to run on macOS. Now only pixel observations are refused there.
- `EnvWrapper.base_env` recursed infinitely (existing bug).
- `ReplayBuffer.load()` never set `_episodes_length`, so sampling from npz datasets failed (existing bug).
- torch ≥ 2.6 defaults `torch.load(weights_only=True)`, which breaks pickled snapshots. `load_checkpoint` and the
  evaluation runner now pass `weights_only=False`.
- The training CSV logger fixes its columns at the first row and silently drops later new keys. Ant Wind
  evaluation therefore logs every split in one row.
- The repo test `test_package_init_annotations` *rewrites* every `.py` file under the repo root, including a
  virtualenv inside it. It now skips hidden folders. The `.venv` was rebuilt.
- **Environment pins:** dm-control 1.0.8 fails with numpy 2, so `numpy<2`. `hydra.main(version_base=…)` needs
  hydra ≥ 1.2. submitit 1.5.4's plugin loader is broken on Python 3.9.
- The evaluation defaults used magnitudes 0.5 and 1.0, outside the training range, and placed angles on quadrant
  edges, so no point was labelled `ood`. Both are fixed.

## 6. Limitations and next steps
1. **Run on the cluster:** a 5M-frame RND collection (about 5 h), then the sweep of 40 offline runs (about
   1–2 GPU-h each at the default network sizes). The Mac is about 5× slower on CPU, and there is no MPS path.
2. Add a **TD3 per-wind reference** on a coarse grid. Normalised returns (`norm_return`) need it; until then, use
   `oracle_z` as the upper bound.
3. Run one **strict fold**, where the explorer never saw the held-out wind, to rule out leakage through
   exploration.
4. The relabel cache in `train_offline` is shared across folds on purpose, since filtering happens after loading.
   z is inferred once per evaluation, because Ant Wind rewards are deterministic.
5. `fb_loss_eval` recomputes the classic FB loss. A variant with a different loss should override it, or expose
   its own loss function to the diagnostics.
