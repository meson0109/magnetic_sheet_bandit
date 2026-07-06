#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."
export MPLCONFIGDIR="${MPLCONFIGDIR:-/tmp/magnetic_sheet_bandit_mpl}"
export MAGNETIC_SHEET_RUN_SCRIPT="scripts/run_no_protected_planar_passive_mcts_bo.sh"
"${PYTHON:-python}" -m magnetic_sheet_bandit.run \
  --config configs/triangle_wave_no_protected_planar_passive.json \
  --backend voxelyze \
  --method mcts_bo \
  --iterations 120 \
  --init-samples 12 \
  --candidate-count 96 \
  --oracle-batch-size 1 \
  --archive-size 24 \
  --retrain-interval 8
