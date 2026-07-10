# Results Cleanup Log

Date: 2026-07-09

本次清理目标：删除中断运行、smoke 测试目录和明显临时结果，保留已经完成的主要 MCTS-BO 结果。

## Deleted

Smoke / UI / parallel test folders:

- `adaptive_articulated_smoke`
- `articulated_smoke`
- `fact_planar_passive_smoke`
- `fact_planar_passive_smoke2`
- `fact_smooth_smoke`
- `fact_ui_smoke`
- `no_protected_smoke`
- `parallel_mock_smoke`
- `parallel_voxelyze_smoke`

Short test or interrupted MCTS-BO folders:

- `mcts_bo_run_006`
- `mcts_bo_run_012`
- `mcts_bo_run_013`
- `mcts_bo_run_014`
- `mcts_bo_run_015`
- `mcts_bo_run_016`
- `mcts_bo_run_017`
- `mcts_bo_run_018`
- `mcts_bo_run_019`
- `mcts_bo_run_020`
- `mcts_bo_run_023`

## Kept

Completed or stage-representative MCTS-BO folders:

- `mcts_bo_run_001` to `mcts_bo_run_005`
- `mcts_bo_run_007`
- `mcts_bo_run_008`
- `mcts_bo_run_009` to `mcts_bo_run_011`
- `mcts_bo_run_021`
- `mcts_bo_run_022`

Notes:

- `mcts_bo_run_023` was the interrupted continuation after `mcts_bo_run_022`; it stopped at 32 / 250 iterations and did not improve the best design.
- `mcts_bo_run_022` is the fixed `B = 0.03 T` width-mode result with 8-worker parallel evaluation.
- `mcts_bo_run_021` is still the best numerical result among the retained runs, but it used stronger field optimization.

## 2026-07-11 Cleanup

Archived stage-representative MCTS-BO results to:

```text
results/archive/mcts_bo_2026_07_point_target/
```

Moved:

- `mcts_bo_run_001` to `mcts_bo_run_005`
- `mcts_bo_run_007` to `mcts_bo_run_011`
- `mcts_bo_run_021` to `mcts_bo_run_023`
- `mcts_bo_run_027` to `mcts_bo_run_031`

Moved demo:

- `minimal_clamped_hinge_demo_001` to `results/archive/demos/`

Deleted temporary or interrupted folders:

- `mcts_bo_beam_inverse_seedtest`
- `mcts_bo_beam_inverse_smoke`
- `mcts_bo_run_024`
- `mcts_bo_run_025`
- `mcts_bo_run_026`

Important correction:

- The old note saying `mcts_bo_run_023` was deleted is obsolete. A later complete `mcts_bo_run_023` was generated and archived in the 2026-07 batch.
