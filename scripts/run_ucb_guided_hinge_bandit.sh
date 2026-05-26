#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."
export MPLCONFIGDIR="${MPLCONFIGDIR:-/tmp/magnetic_sheet_bandit_mpl}"
export MAGNETIC_SHEET_RUN_SCRIPT="scripts/run_ucb_guided_hinge_bandit.sh"
python -m magnetic_sheet_bandit.run \
  --config configs/triangle_wave_guided_hinge_bandit.json \
  --backend voxelyze \
  --method ucb \
  --iterations 20 \
  --init-samples 10 \
  --candidate-count 1000
