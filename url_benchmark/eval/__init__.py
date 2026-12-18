# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
"""Agent-agnostic, context-aware zero-shot evaluation (in-distribution vs held-out wind)
and failure-mode diagnostics for Forward-Backward agents.

Modules
-------
contexts     eval contexts (wind angle/magnitude) and the quadrant split
protocols    ZeroShotAgent protocol + FBAdapter
tasks        task-name -> reward object (delegates to url_benchmark.goals)
zinfer       z sources: train_mix, test_wind, oracle_z, random
rollout      episode rollouts recording returns, Q-hat, trajectories
diagnostics  Q-vs-MC error, FB loss on held-out data, orthonormality, embedding shift, drift
aggregate    normalization, IQM + stratified bootstrap CI, probability of improvement
plots        polar return-vs-angle, magnitude curve, diagnostic heatmap, ID-vs-OOD bars
runner       evaluate(...) -> long-format DataFrame, and the CLI
"""
