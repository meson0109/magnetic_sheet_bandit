# MCTS-BO 主线实验归档

归档时间：2026-05-24  
归档位置：`results/archive/mcts_bo/`

这批实验对应当前主线：

```text
MCTS / UCB 选择离散搜索策略
  ↓
BO / surrogate 在连续参数空间里预筛候选
  ↓
Voxelyze 作为真实仿真 oracle
  ↓
用真实结果更新 archive 与 MCTS 统计
```

使用脚本：

```bash
./scripts/run_mcts_bo_bandit.sh
```

配置主要来自：

```text
configs/triangle_wave_hinge_sharp_bandit.json
```

目标是带前段平直区的 triangle wave 形状匹配。

## 结果概览

| 文件夹 | 迭代数 | best iteration | best reward | shape error | B magnitude | 简要评价 |
|---|---:|---:|---:|---:|---:|---|
| `mcts_bo_run_001` | 120 | 106 | -0.116109 | 0.116109 | 0.090000 | 早期 MCTS-BO 主线结果，能看到一定弯曲，但整体仍偏平/偏保守 |
| `mcts_bo_run_002` | 120 | 111 | -0.122835 | 0.122835 | 0.075080 | 运行后发现 Voxelyze 位置解析顺序问题；已用修正后的 parser 重生成 finalData，但搜索过程本身受旧 reward 影响 |
| `mcts_bo_run_003` | 120 | 96 | -0.014728 | 0.014728 | 0.071741 | 当前最好结果，整体三角波趋势明显，说明 MCTS-BO + warm start + B 优化路线有效 |

## `mcts_bo_run_001`

路径：

```text
results/archive/mcts_bo/mcts_bo_run_001
```

特点：

- `shape_error = 0.116109`
- `B_magnitude = 0.09`
- 可以形成一定弯折，但整体接近目标的程度仍有限。
- 搜索尚未充分利用后续修正后的 Voxelyze 坐标映射。

保留意义：

- 作为 MCTS-BO 主线初始版本的基线。
- 用于对比后续 003 的改进幅度。

## `mcts_bo_run_002`

路径：

```text
results/archive/mcts_bo/mcts_bo_run_002
```

特点：

- `shape_error = 0.122835`
- `B_magnitude = 0.075080`
- 当时图中出现大量“点云断裂/点飞离主体”的现象。

后续诊断：

- 材料本身是连通的，不是生成了很多孤立小岛。
- 问题主要来自 Voxelyze 输出坐标回填顺序错误。
- 原论文代码的 voxel global index 顺序是：

```text
for z:
  for y:
    for x:
```

也就是 `x` 变化最快。

- 之前使用 NumPy 默认 flatten 顺序，导致 Voxelyze 输出位置被塞回错误的 `(x, y, z)` 格子。
- 修复后，重新解析该 run 的 best XML，相邻体素异常分离数量从 108 变成 0。

保留意义：

- 记录一个重要 bug：Voxelyze 结果解析顺序会直接影响 reward 和点云图。
- 该 run 的 finalData 已重新生成，但搜索过程中的 reward 仍然来自旧解析，因此不作为最终方法效果判断。

## `mcts_bo_run_003`

路径：

```text
results/archive/mcts_bo/mcts_bo_run_003
```

特点：

- `shape_error = 0.014728`
- `B_magnitude = 0.071741`
- 当前三次 MCTS-BO 中效果最好。
- 相比早期 UCB/local/multi-local 结果，整体曲线更接近目标三角波。
- 没有之前明显的点云断裂和反卷问题。

主要进步：

- 搜索能找到合适的外磁场强度，而不是固定低场强导致弯折不足。
- MCTS/BO 的候选筛选比纯 UCB 更有效。
- 修正 Voxelyze 坐标映射后，点云图更可信。

仍然存在的问题：

- 前段 flat prefix 到第一个下折之间，模拟结果是连续斜下去，而不是保持平直后集中折弯。
- 这说明优化器为了降低整体误差，让前段也提前参与了变形。
- 如果后续论文强调“前段为连接/夹持/非变形功能区”，需要加入更通用的 prefix 功能约束。

建议后续改进：

```text
prefix_flatness_error =
  flat prefix 区域 z 偏移
  +
  flat prefix 区域 slope 大小
```

或者：

```text
flat prefix 区域限制开孔
transition 区域允许集中折弯
```

这不是三角波专用调参，而是一个更通用的“功能区保持”约束。

## 当前结论

这批结果说明：

1. 单纯全局 UCB 容易变成随机调参。
2. 局部 multi-local bandit 能改善局部反馈，但仍容易陷入当前 best 附近。
3. MCTS-BO 路线更适合当前问题，因为它能把：

```text
离散策略选择
连续参数优化
真实仿真校准
```

组合在一个闭环里。

4. 外磁场强度是关键变量，不应固定为单一值。
5. 后续最重要的问题不是继续单纯降低全局 error，而是加入更合理的局部/功能区约束，例如：

- 前段平直保持。
- 折弯区集中变形。
- 材料连通性。
- 避免局部反卷。
- 多目标 Pareto 记录。

## 后续推荐运行方式

后续继续跑新实验时，根目录会自动生成新的：

```text
results/mcts_bo_run_004
results/mcts_bo_run_005
...
```

当某次结果值得保留时，再移动到：

```text
results/archive/mcts_bo/
```

并更新本文件。

## 2026-07-06 FACT hinge-panel 版本

本次更新不是继续自由搜索任意空洞，而是把拓扑改成更容易解释的 FACT/compliant-mechanism 思路：

```text
protected flat panel
  ↓
regular panel
  ↓
transition panel
  ↓
hinge candidate / notch
```

也就是说，空洞不再是“哪里都可以随机挖”，而是更接近“在可能需要折弯的位置形成柔性铰链，在需要保持形状的位置保持面板完整”。这样后续讲论文时，可以把结构解释成“面板 + 柔性铰链”的物理拓扑，而不是只能说搜索器碰巧找到了一个形状。

运行脚本：

```bash
PYTHON=/home/mesonluuuu/miniforge3/envs/magsoft/bin/python ./scripts/run_fact_mcts_bo_bandit.sh
```

配置：

```text
configs/triangle_wave_fact_hinge_panel.json
```

结果位置：

```text
results/mcts_bo_run_001
```

注意：这个文件夹目前还没有移动进 `archive/mcts_bo/`，因为其中包含交互式 UI 和本次新生成的完整结果。后续确认保留后，可以再归档。

### 结果指标

| 项目 | 数值 |
|---|---:|
| reward | -0.012872 |
| shape error | 0.012872 |
| slope mismatch | 0.053804 |
| curvature mismatch | 0.046543 |
| roughness | 1.014258 |
| B magnitude | 0.069051 |

相对旧主线最好结果：

| 版本 | shape error | B magnitude | 备注 |
|---|---:|---:|---|
| `archive/mcts_bo/mcts_bo_run_003` | 0.014728 | 0.071741 | 旧 MCTS-BO 最好结果 |
| `results/mcts_bo_run_001` | 0.012872 | 0.069051 | FACT hinge-panel + UI 版本 |

本次 FACT 版本在数值上比旧 best 更低，同时输出中保留了每个体素的机制角色和磁化方向，便于解释“哪里是铰链、哪里是面板、每一段磁化方向如何变化”。

### 新增输出

```text
results/mcts_bo_run_001/best_viewer.html
```

这是一个自包含的交互式 HTML 结果查看器，可以直接用浏览器打开。功能包括：

- 三维点云查看最终形状。
- 鼠标拖拽或滑条绕 z 轴/俯仰旋转。
- 可切换显示目标点云。
- 可切换显示磁化箭头。
- 磁化箭头按 segment 聚合，避免每个体素一个箭头导致图太乱。
- 颜色表示机制角色，而不是简单高度上色。

关键数据文件：

```text
results/mcts_bo_run_001/best_voxel_design.csv
results/mcts_bo_run_001/best_voxel_design_role_map.json
results/mcts_bo_run_001/best_design.json
results/mcts_bo_run_001/finalData/finalShape3D_isometric.png
```

其中 `best_voxel_design.csv` 包含体素坐标、材料有无、磁化方向和 `mechanism_role`，是后续解释与画图最重要的文件。

### 本次结论

这次结果说明 FACT 风格参数化是值得继续走的，因为它同时改善了两件事：

1. 数值结果略优于旧 MCTS-BO best。
2. 拓扑结构更容易解释，不再只是黑盒搜索出来的空洞图案。

后续真正要验证的是：这种 hinge-panel 约束能否迁移到其他目标形状，而不只是 triangle wave。

## 2026-07-06 smooth FACT hinge-band 版本

在检查 `results/mcts_bo_run_001/best_viewer.html` 后发现，第一版 FACT 虽然数值更好，但仍然存在两个物理解释问题：

```text
1. hinge 区域过硬，很多时候只有单列切口。
2. 磁化方向逐 segment 独立，flat prefix 和 panel 内也会出现 0/pi 级别突变。
```

因此新增：

```text
parameterization = fact_smooth_hinge_panel
```

运行脚本：

```bash
PYTHON=/home/mesonluuuu/miniforge3/envs/magsoft/bin/python ./scripts/run_fact_smooth_mcts_bo_bandit.sh
```

配置：

```text
configs/triangle_wave_fact_smooth_hinge_panel.json
```

结果位置：

```text
results/mcts_bo_run_002
```

交互 UI：

```text
results/mcts_bo_run_002/best_viewer.html
```

### 结果指标

| 项目 | 数值 |
|---|---:|
| reward | -0.040406 |
| shape error | 0.037524 |
| slope mismatch | 0.115876 |
| curvature mismatch | 0.058252 |
| roughness | 0.192168 |
| B magnitude | 0.079558 |

它的 shape error 不如第一版 FACT 的 `0.012872`，但机制更干净：

| 指标 | 第一版 FACT `mcts_bo_run_001` | smooth FACT `mcts_bo_run_002` |
|---|---:|---:|
| max adjacent magnetization jump | 3.141593 | 0.850000 |
| mean adjacent magnetization jump | 1.880426 | 0.522257 |
| actual hinge segments with holes | 3 | 7 |

实际空洞分布：

```text
protected panel: 0 / 30 voxels are holes
panel:           0 / 100 voxels are holes
transition:      0 / 15 voxels are holes
hinge:           7 / 35 voxels are holes
```

这说明新版确实把空洞集中到了 hinge band，而不是在平直区乱挖；磁化方向也不再出现相邻 segment 直接反向的硬突变。

### 设计取舍

第一版 FACT 更像“数值最优”，但存在不可解释的局部突变。  
smooth FACT 更像“机制可解释”，但因为搜索空间受限，120 轮内 shape error 更高。

后续建议：

```text
1. 保留 smooth FACT 作为主线参数化。
2. 增加迭代数或 warm-start smooth 版本自己的 archive，而不是 warm-start 旧 FACT。
3. 继续优化 hinge band 宽度和 transition 参与方式。
4. 对比 triangle wave / sine / sheet pit，验证这种物理先验是否能泛化。
```
