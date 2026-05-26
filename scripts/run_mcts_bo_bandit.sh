#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."
export MPLCONFIGDIR="${MPLCONFIGDIR:-/tmp/magnetic_sheet_bandit_mpl}"
export MAGNETIC_SHEET_RUN_SCRIPT="scripts/run_mcts_bo_bandit.sh"
python -m magnetic_sheet_bandit.run \
  --config configs/triangle_wave_hinge_sharp_bandit.json \
  --backend voxelyze \
  --method mcts_bo \
  --iterations 120 \
  --init-samples 12 \
  --candidate-count 96 \
  --oracle-batch-size 1 \
  --archive-size 24 \
  --retrain-interval 8 \
  --warm-start-design results/archive/b_sweep/b_sweep_run_001/B_0p060/best_design.json \
  --warm-start-design results/archive/multi/multi_local_run_003/best_design.json
