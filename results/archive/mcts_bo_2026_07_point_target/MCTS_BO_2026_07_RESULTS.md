# 2026-07 MCTS-BO Results Archive

本目录归档 2026 年 7 月这一批 MCTS-BO / 机制语法 / 点目标反馈实验。

这批实验的主要结论不是“继续堆轮次就能解决”，而是：

- 旧的 `legacy_position` / `target_edge_position` 指标容易被边缘贴合、局部翻面、末端代偿钻空子。
- `voxel_position` 全体素目标点指标更严格，但仍然不能单独保证物理机制正确。
- 第一钝角/过渡段是当前最难的位置，因为它靠近固定端，同时目标切线发生突变。
- 后续重构应把三角波先表达为 panel-hinge 机械链：先保证第一钝角机制明确，再谈空洞、宽度模式和 3D 扭转。

## Run Summary

| Run | Iterations | Metric | Script / Source | Best shape error | Notes |
|---|---:|---|---|---:|---|
| `mcts_bo_run_001` | 120 | `legacy_position` | `scripts/run_fact_mcts_bo_bandit.sh` | 0.012872 | FACT 早期尝试，数值低但物理可解释性不足 |
| `mcts_bo_run_002` | 120 | `legacy_position` | `scripts/run_fact_smooth_mcts_bo_bandit.sh` | 0.037524 | 平滑机制尝试 |
| `mcts_bo_run_003` | 120 | `legacy_position` | `scripts/run_fact_planar_passive_mcts_bo_bandit.sh` | 0.051569 | 平面/被动材料机制尝试 |
| `mcts_bo_run_004` | 120 | `legacy_position` | `scripts/run_no_protected_planar_passive_mcts_bo.sh` | 0.024536 | 去 protected 前缀尝试 |
| `mcts_bo_run_005` | 250 | `legacy_position` | `scripts/run_articulated_panel_hinge_large_mcts_bo.sh` | 0.048169 | panel-hinge 大结构早期结果 |
| `mcts_bo_run_007` | 250 | `legacy_position` | `scripts/run_articulated_panel_hinge_large_mcts_bo.sh` | 0.034772 | panel-hinge 大结构继续尝试 |
| `mcts_bo_run_008` | 80 | `legacy_position` | direct python/module call | 0.059577 | 短测试，保留作过程记录 |
| `mcts_bo_run_009` | 250 | `legacy_position` | `scripts/run_articulated_panel_hinge_large_mcts_bo.sh` | 0.022374 | 旧指标下较好，但仍有代偿风险 |
| `mcts_bo_run_010` | 250 | `legacy_position` | `scripts/run_articulated_panel_hinge_large_prefix_mcts_bo.sh` | 0.026658 | 加长前缀/夹持段尝试 |
| `mcts_bo_run_011` | 250 | `legacy_position` | `scripts/run_articulated_panel_hinge_large_prefix_mcts_bo.sh` | 0.026658 | 与 010 接近 |
| `mcts_bo_run_021` | 250 | `legacy_position` | direct python/module call | 0.021204 | 旧指标下效果看似较好，但第一钝角仍不稳 |
| `mcts_bo_run_022` | 250 | `legacy_position` | direct python/module call | 0.039573 | 固定 B=0.03、8 worker 版本，弯折不足 |
| `mcts_bo_run_023` | 250 | `target_edge_position` | `scripts/run_articulated_width_mode_long_prefix_B0p030_mcts_bo.sh` | 0.047447 | 12 worker / width-mode，仍主要看边缘 |
| `mcts_bo_run_027` | 250 | `target_edge_position` | direct python/module call | 0.022844 | 边缘指标下较低，但不能保证截面不翻转 |
| `mcts_bo_run_028` | 500 | `target_edge_position` | `manual:point_feedback_500_B0p030` | 0.047294 | 点反馈雏形，但真实评分仍偏边缘 |
| `mcts_bo_run_029` | 500 | `target_edge_position` | `manual:mechanism_hinge_band_500_B0p030` | 0.027517 | 机制 hinge band 尝试，出现明显扭转/卷曲 |
| `mcts_bo_run_030` | 250 | `target_edge_position` | `scripts/run_articulated_width_mode_long_prefix_B0p030_mcts_bo.sh` | 0.037478 | 过渡段出现拧麻花，暴露边缘指标问题 |
| `mcts_bo_run_031` | 500 | `voxel_position` | `manual:voxel_point_target_500_B0p030` | 0.054367 | 第一版全体素目标点评分；仍有 x=20-27 截面翻转，说明需要机制重构 |

## Keep / Delete Decision

保留：

- `mcts_bo_run_001` 到 `mcts_bo_run_031` 中有完整 `history.csv` 和主要结果的阶段代表。
- `mcts_bo_run_031` 作为全体素目标点评分的基线。

删除：

- `mcts_bo_beam_inverse_smoke`
- `mcts_bo_beam_inverse_seedtest`
- `mcts_bo_run_024`
- `mcts_bo_run_025`
- `mcts_bo_run_026`

这些目录是 smoke、seed 测试或中断/缺 viewer 的不完整结果，不再作为阶段结果保留。

## Next Refactor Direction

下一版不要继续在旧全局搜索上补 reward 权重，而是重写为：

1. 目标曲线分析：找到 straight panel 与 sharp hinge，特别是第一个钝角。
2. 机制语法：panel 保持近似刚性、hinge 承担转角，过渡段只做连接。
3. 局部姿态目标：不只看点位置，还要看局部切线、截面方向和是否无意义翻面。
4. 逐段优化：从固定端到末端，先把第一个钝角做对，再优化后续 panel/hinge。
