#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."
export MPLCONFIGDIR="${MPLCONFIGDIR:-/tmp/magnetic_sheet_bandit_mpl}"
export MAGNETIC_SHEET_RUN_SCRIPT="scripts/run_fact_mcts_bo_bandit.sh"
"${PYTHON:-python}" -m magnetic_sheet_bandit.run \
  --config configs/triangle_wave_fact_hinge_panel.json \
  --backend voxelyze \
  --method mcts_bo \
  --iterations 120 \
  --init-samples 12 \
  --candidate-count 96 \
  --oracle-batch-size 1 \
  --archive-size 24 \
  --retrain-interval 8 \
  --warm-start-design results/archive/mcts_bo/mcts_bo_run_003/best_design.json
