#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."
export MPLCONFIGDIR="${MPLCONFIGDIR:-/tmp/magnetic_sheet_bandit_mpl}"
export MAGNETIC_SHEET_RUN_SCRIPT="scripts/run_articulated_width_mode_long_prefix_B0p030_mcts_bo.sh"
"${PYTHON:-python}" -m magnetic_sheet_bandit.run \
  --config configs/triangle_wave_articulated_width_mode_long_prefix_B0p030.json \
  --backend voxelyze \
  --method mcts_bo \
  --iterations 250 \
  --init-samples 16 \
  --candidate-count 32 \
  --oracle-batch-size 1 \
  --archive-size 32 \
  --retrain-interval 8
