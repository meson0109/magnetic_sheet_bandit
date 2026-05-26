#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."
export MPLCONFIGDIR="${MPLCONFIGDIR:-/tmp/magnetic_sheet_bandit_mpl}"
/home/mesonluuuu/miniforge3/envs/magsoft/bin/python -m magnetic_sheet_bandit.b_sweep \
  --config configs/triangle_wave_hinge_sharp_bandit.json \
  --best-design results/multi_local_run_003/best_design.json \
  --backend voxelyze \
  --b-values 0.03 0.06 0.09 \
  --results-dir results/b_sweep_run_001
