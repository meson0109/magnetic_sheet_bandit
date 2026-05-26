#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."
export MPLCONFIGDIR="${MPLCONFIGDIR:-/tmp/magnetic_sheet_bandit_mpl}"
export MAGNETIC_SHEET_RUN_SCRIPT="scripts/run_multi_local_sharp_bandit.sh"
python -m magnetic_sheet_bandit.run \
  --config configs/triangle_wave_hinge_sharp_bandit.json \
  --backend voxelyze \
  --method multi_local \
  --iterations 250 \
  --init-samples 12 \
  --candidate-count 0
