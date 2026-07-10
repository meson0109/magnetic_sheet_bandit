#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."
export MPLCONFIGDIR="${MPLCONFIGDIR:-/tmp/magnetic_sheet_bandit_mpl}"
export MAGNETIC_SHEET_RUN_SCRIPT="scripts/run_articulated_width_mode_long_prefix_B0p030_mcts_bo.sh"
DEFAULT_PYTHON="/home/mesonluuuu/miniforge3/envs/magsoft/bin/python"
if [[ ! -x "$DEFAULT_PYTHON" ]]; then
  DEFAULT_PYTHON="python"
fi
"${PYTHON:-$DEFAULT_PYTHON}" -m magnetic_sheet_bandit.run \
  --config configs/triangle_wave_articulated_width_mode_long_prefix_B0p030.json \
  --backend voxelyze \
  --method mcts_bo \
  --iterations 250 \
  --init-samples 12 \
  --candidate-count 96 \
  --oracle-batch-size 12 \
  --parallel-workers 12 \
  --archive-size 32 \
  --retrain-interval 8
