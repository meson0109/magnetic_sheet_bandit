# Results Archive Index

整理时间：2026-05-24 00:48 左右。  
更新：2026-05-24，`multi_local_run_*` 已归档到 `archive/multi/`。  
更新：2026-05-24 11:00 后，`mcts_bo_run_001~003` 已归档到 `archive/mcts_bo/`，详见 `archive/mcts_bo/MCTS_BO_RESULTS.md`。

当前 `results/` 根目录只保留新跑出来、尚未归档的结果。早期探索实验已经按方法归档到 `results/archive/`，避免和后续正式实验混在一起。

更新：2026-07-11，`mcts_bo_run_001~031` 中阶段代表结果已归档到 `archive/mcts_bo_2026_07_point_target/`；中断或 smoke 结果已清理。详见 `archive/mcts_bo_2026_07_point_target/MCTS_BO_2026_07_RESULTS.md`。

## 当前保留

| 文件夹 | 时间 | 脚本/方法 | 配置 | 维度 | 备注 |
|---|---|---|---|---:|---|
| 暂无 | - | - | - | - | 新实验跑完后会先出现在 `results/` 根目录，确认值得保留后再归档 |

## `archive/mcts_bo`

当前主线 MCTS-BO 实验。它将 MCTS/UCB 的离散策略选择、BO/surrogate 的连续参数预筛选，以及 Voxelyze 真实仿真 oracle 组合起来。

详细结果见：

```text
archive/mcts_bo/MCTS_BO_RESULTS.md
```

| 文件夹 | 时间 | 脚本/方法 | 配置 | 迭代 | 备注 |
|---|---|---|---|---:|---|
| `mcts_bo_run_001` | 2026-05-24 | `run_mcts_bo_bandit.sh` / `mcts_bo` | `triangle_wave_hinge_sharp_bandit.json` | 120 | MCTS-BO 早期主线结果，效果有限 |
| `mcts_bo_run_002` | 2026-05-24 | `run_mcts_bo_bandit.sh` / `mcts_bo` | `triangle_wave_hinge_sharp_bandit.json` | 120 | 暴露 Voxelyze 输出坐标映射顺序问题；已修复 parser，不作为最终效果判断 |
| `mcts_bo_run_003` | 2026-05-24 | `run_mcts_bo_bandit.sh` / `mcts_bo` | `triangle_wave_hinge_sharp_bandit.json` | 120 | 当前最好结果，三角波趋势明显，后续需优化 flat prefix 到第一折弯的过渡 |

## `archive/mcts_bo_2026_07_point_target`

2026 年 7 月主线 MCTS-BO / 机制语法 / 点目标反馈实验。

详细结果见：

```text
archive/mcts_bo_2026_07_point_target/MCTS_BO_2026_07_RESULTS.md
```

关键结论：

- 旧 `target_edge_position` 指标容易被边缘贴合、局部翻面、末端代偿钻空子。
- `mcts_bo_run_031` 引入 `voxel_position` 全体素目标点后，评分更严格，但仍暴露 x=20-27 截面翻转。
- 下一阶段应重构为 panel-hinge 机械链，优先明确第一个钝角，而不是继续堆 reward 权重。

## `archive/multi`

旧 `multi_local` 多目标局部 bandit 实验。它们证明了“局部 segment/action”比全局 UCB 更接近学习过程，但仍然容易被一个当前 best 牵着走并陷入局部最优，因此已归档；后续主线转到 `mcts_bo`。

| 文件夹 | 时间 | 脚本/方法 | 配置 | 维度 | 迭代 | 备注 |
|---|---|---|---|---:|---:|---|
| `multi_local_run_001` | 2026-05-23 19:21 | `run_multi_local_bandit.sh` / `multi_local` | `triangle_wave_hinge_bandit.json` | 36 | 250 | 早期局部多目标 bandit，非 sharp 版本 |
| `multi_local_run_002` | 2026-05-23 19:49 | `run_multi_local_bandit.sh` / `multi_local` | `triangle_wave_hinge_bandit.json` | 36 | 250 | 早期局部多目标 bandit，中途/过程结果 |
| `multi_local_run_003` | 2026-05-23 22:46 | `run_multi_local_sharp_bandit.sh` / `multi_local` | `triangle_wave_hinge_sharp_bandit.json` | 108 | 250 | sharp 版本，尚未加入 B 场强优化时的 best；后续 `b_sweep_run_001` 由它派生 |
| `multi_local_run_004` | 2026-05-24 00:51 | `run_multi_local_sharp_bandit.sh` / `multi_local` | `triangle_wave_hinge_sharp_bandit.json` | 109 | 250 | 加入 B 场强参数后的 multi_local 旧路线；因为策略仍偏局部调参，归档不作为主线 |

## `archive/ucb`

早期 UCB / BO-UCB / Gaussian-process-like 全局搜索实验。它们主要用于证明“全局一个 reward + 高维参数搜索”容易变成调参，不适合作为当前主路线。

| 文件夹 | 文件时间 | 大致来源 | 备注 |
|---|---|---|---|
| `ucb_10fouriers` | 2026-05-20 15:25 | 早期 10 Fourier 参数基线 | 完整片磁化方向低维参数化，旧实验 |
| `ucb_run_001` | 2026-05-22 11:40 | 早期 UCB 空洞/混合尝试 | 配置不可完全追溯 |
| `ucb_run_002` | 2026-05-23 11:10 | `run_ucb_bandit.sh` 改正前 | 高维 CPPN/空洞版本，reward 尺度明显失败 |
| `ucb_run_003` | 2026-05-23 11:22 | `run_ucb_bandit.sh` | `segmented_2d` 完整片基线 |
| `ucb_run_004` | 2026-05-23 11:26 | `run_ucb_hinge_bandit.sh` | `segmented_2d_hinge`，早期 hinge 效果相对较好 |
| `ucb_run_005` | 2026-05-23 11:39 | `run_ucb_guided_hinge_bandit.sh` | 曲率引导空洞版本，约束过硬，效果不建议继续沿用 |

## `archive/local`

早期 local segment bandit 实验。它们还不是现在的 `multi_local` 多反馈版本，主要用于验证“局部 segment/action 可以比全局 UCB 更像学习过程”。

| 文件夹 | 创建时间 | 脚本/方法 | 配置 | 维度 | 迭代 | 备注 |
|---|---|---|---|---:|---:|---|
| `local_run_001` | 2026-05-23 11:53 | `run_local_hinge_bandit.sh` / `local` | `triangle_wave_hinge_bandit.json` | 30 | 30 | 短 smoke/早期测试 |
| `local_run_002` | 2026-05-23 15:13 | `run_local_hinge_bandit.sh` / `local` | `triangle_wave_hinge_bandit.json` | 30 | 250 | 旧 local 版本 |
| `local_run_003` | 2026-05-23 16:59 | `run_local_hinge_bandit.sh` / `local` | `triangle_wave_hinge_bandit.json` | 36 | 250 | 引入/调整 hinge 参数后的旧版本 |
| `local_run_004` | 2026-05-23 18:23 | `run_local_hinge_bandit.sh` / `local` | `triangle_wave_hinge_bandit.json` | 36 | 250 | 旧 local 版本，和后续 B sweep 不可直接对比 |
| `local_run_005` | 2026-05-23 18:53 | `run_local_hinge_bandit.sh` / `local` | `triangle_wave_hinge_bandit.json` | 36 | 250 | 旧 local 版本，未生成最终 best 文件 |

## `archive/b_sweep`

| 文件夹 | 时间 | 来源 | 作用 |
|---|---|---|---|
| `b_sweep_run_001` | 2026-05-23 23:15 | `multi_local_run_003/best_design.json` | 同一旧 best 设计分别在 `B=0.03/0.06/0.09` 下重仿真，用来证明 0.06T 附近弯折幅度更接近目标 |

## `archive/misc`

| 文件夹 | 时间 | 说明 |
|---|---|---|
| `desired_shape` | 2026-05-23 18:23 | 旧版自动生成目标点云图。后续不再单独生成；每个结果图里已经包含 target 点云 |

## 后续约定

- 新实验优先看 `run_metadata.json` 和 `config_snapshot.json`，不要只凭文件夹名判断。
- `mcts_bo_run_*` 是当前主线实验，暂时保留在 `results/` 根目录。
- 旧 `multi_local_run_*` 已归档到 `results/archive/multi/`。
- `desired_shape` 不再自动生成；最终图和每个保存的个体图会直接叠加 target。
