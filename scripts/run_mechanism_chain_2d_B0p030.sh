#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."

export MPLCONFIGDIR="${MPLCONFIGDIR:-/tmp/magnetic_sheet_bandit_mpl}"
export MAGNETIC_SHEET_RUN_SCRIPT="scripts/run_mechanism_chain_2d_B0p030.sh"
PYTHON_BIN="${PYTHON_BIN:-/home/mesonluuuu/miniforge3/envs/magsoft/bin/python}"

"${PYTHON_BIN}" -m magnetic_sheet_bandit.run \
  --config configs/triangle_wave_mechanism_chain_2d_B0p030.json \
  --backend voxelyze \
  --method mechanism_chain \
  --iterations 300 \
  --init-samples 12 \
  --candidate-count 96 \
  --oracle-batch-size 12 \
  --parallel-workers 12 \
  --archive-size 24 \
  --seed 11
