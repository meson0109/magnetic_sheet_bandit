# Magnetic Sheet Bandit

这个文件夹是一个新的、最小化的磁软薄片逆向设计项目骨架。它参考了
`data_driven_magnetic_soft_material_design-main` 的仿真流程，但不搬运完整
MAP-Elites/NN 体系，而是先建立更清楚的 bandit 优化闭环。

第一阶段目标：

```text
CPPN 权重参数
-> CPPN(x,y,z) 生成 material/hole、Mtheta、Mphi
-> 生成 30 x 5 x 1 梁/薄片的空洞拓扑和体素磁化方向
-> 调用 Voxelyze 真实仿真
-> 计算与 triangleWave 目标曲线的误差
-> 返回 reward
-> UCB bandit 选择下一组参数
```

## 目录结构

```text
magnetic_sheet_bandit/
  magnetic_sheet_bandit/        # 核心 Python 包
    config.py                   # 实验配置 dataclass
    geometry.py                 # 5 x 15 x 1 薄片、固定边、目标边
    magnetization.py            # Fourier/CPPN 参数 -> material + 磁化方向
    target.py                   # triangleWave / sine 目标曲线
    reward.py                   # shape error / roughness / reward
    evaluator.py                # evaluate(params) 总入口
    legacy_voxelyze.py          # 复用原项目写 .vxa / _M.xml 并调用 Voxelyze
    bandit.py                   # UCB bandit 和保留的 baseline 方法
    voxelyze_runner.py          # Voxelyze 可执行文件适配器
    run.py                      # 命令行入口
  configs/
    triangle_wave_bandit.json   # 当前主实验配置
  scripts/
    run_ucb_bandit.sh
  bin/
    voxelyze                    # 从原论文代码复制来的已编译 Voxelyze
  results/                      # 实验输出
  logs/
    step0_environment_check.md
```

## 运行方式

当前主入口是 UCB bandit + 真实 Voxelyze triangleWave：

```bash
cd /home/mesonluuuu/lab/magnetic_sheet_bandit
conda activate magsoft
./scripts/run_ucb_bandit.sh
```

等价手动命令：

```bash
python3.10 -m magnetic_sheet_bandit.run \
  --config configs/triangle_wave_bandit.json \
  --backend voxelyze \
  --method ucb \
  --iterations 5 \
  --init-samples 2
```

输出会写到：

```text
results/ucb_run_001/history.csv
results/ucb_run_001/best_design.json
results/ucb_run_001/best_shape.csv
results/ucb_run_001/best_shape.png
results/ucb_run_001/best_final_positions.csv
results/ucb_run_001/best_material.csv
results/ucb_run_001/finalData/finalShape3D_sideXZ.png
results/ucb_run_001/finalData/finalShape3D_side2XZ.png
results/ucb_run_001/finalData/finalShape3D_topXY.png
results/ucb_run_001/finalData/finalShape3D_topYZ.png
results/ucb_run_001/finalData/finalShape3D_isometric.png
results/ucb_run_001/finalData/finalShape3D_isometric2.png
results/desired_shape/TriangleWave_sideXZ.png
results/desired_shape/TriangleWave_side2XZ.png
results/desired_shape/TriangleWave_topXY.png
results/desired_shape/TriangleWave_topYZ.png
results/desired_shape/TriangleWave_isometric.png
results/desired_shape/TriangleWave_isometric2.png
```

## Voxelyze 后端状态

`bin/voxelyze` 已经从原项目复制过来。当前 `backend=voxelyze` 已经可以通过
`legacy_voxelyze.py` 复用原项目的 `.vxa` 和磁化 XML 写入逻辑，先跑类似
`triangleWave` 的真实 Voxelyze 评估。

`desired_shape` 只在缺失时生成，不会每次运行重复覆盖。每次正式运行会自动创建新的结果目录：

```text
results/ucb_run_001
results/ucb_run_002
results/ucb_run_003
...
```

## 和原论文代码的关系

原项目是：

```text
CPPN/MAP-Elites 生成候选结构
-> 写 Voxelyze 文件
-> Voxelyze 真实仿真
-> 计算 fitness/BC
-> 档案选择 + 变异 + 可选 NN 代理模型
```

这个新项目先变成：

```text
UCB bandit 给出 CPPN 权重参数
-> CPPN 生成空洞拓扑和磁化方向
-> evaluate(params) 返回 reward
```

这样更适合之后写论文方法部分，也更容易替换优化策略。

## 后续改进方向

## 当前重构: multi_local 多目标局部 bandit

旧版 `local` 方法仍然保留，但它的问题是仍然依赖一个全局 reward，容易让某个
segment 反复吞掉搜索预算。新版入口是：

```bash
./scripts/run_multi_local_bandit.sh
```

对应命令行参数：

```text
--method multi_local
```

新的核心思路是把一次 Voxelyze 仿真结果拆成局部多目标反馈，而不是只返回一个
整体 fitness。每个 arm 可以理解为：

```text
segment i + local action a
```

当前 action 包括：

```text
theta_flip
phi_up
phi_down
hole_up
hole_down
```

每次局部动作会被拆成下面几类反馈：

```text
local_gain       当前 segment 形状误差是否下降
direction_gain   当前 segment 是否朝正确 z 方向靠近目标
slope_gain       当前 segment 的斜率是否更接近目标斜率
neighbor_gain    相邻 segment 有没有一起改善
remote_damage    非邻近区域有没有被带坏
topology_gain    材料切口/桥接连续性有没有改善
global_gain      整体 reward 是否恶化，作为安全约束而不是唯一目标
```

bandit 更新的是 `segment-action` 的局部价值，而不是“整张片的一套参数值”。
这让方法更接近推荐系统/强化学习中的局部 credit assignment：

```text
哪里错 -> 哪个局部动作尝试修 -> 修完后局部/邻域/全局分别发生什么
```

因此，`multi_local` 才是后续论文方向的主线；`ucb` 和 `local` 更适合作为
baseline。

## 新主线: MCTS-Bandit + BO + Voxelyze Oracle

为了避免把 bandit 误用成“高维连续参数调参器”，现在新增了一个更接近论文方法的
混合搜索入口：

```bash
./scripts/run_mcts_bo_bandit.sh
```

对应命令行参数：

```text
--method mcts_bo
```

核心思路是把优化拆成三层：

```text
MCTS/UCB 选择离散策略
-> 在该策略下生成连续候选参数池
-> 代理模型/BO acquisition 预筛选候选
-> Voxelyze 真实仿真作为 oracle
-> 更新 archive、代理模型、MCTS 节点收益
```

这里 bandit 不再直接决定一整套连续参数，而是决定“下一次预算该花在哪里、用什么
搜索操作”。当前树的两层离散决策是：

```text
region:
  global
  high_error
  left
  center
  right

operator:
  random_explore
  elite_global_mutation
  local_phi_refine
  local_hole_refine
  local_mag_flip
  field_refine
  mixed_local_refine
```

叶节点会从 archive 里的精英设计出发，生成候选池。若已经积累了足够真实仿真数据，
会用 Gaussian Process surrogate 做 BO-style acquisition：

```text
acquisition = predicted_score + kappa * uncertainty
```

然后只把最值得尝试的候选送进 Voxelyze。输出目录中会额外包含：

```text
history.csv      # 每次 oracle 仿真的策略、预测值、真实结果
archive.csv      # Pareto/多样性 archive 中保留的精英设计
mcts_tree.json   # MCTS/UCB 树节点访问次数和均值收益
```

这个入口更适合后续写成：

```text
MCTS-Bandit Guided Bayesian Optimization for Magnetic Soft Material Design
```

它和 `multi_local` 的区别是：

```text
multi_local:
  一个当前设计上做局部动作，仍然容易陷入局部最优。

mcts_bo:
  保留 archive，多策略生成候选，用 surrogate 筛选，再由 Voxelyze 校准。
  bandit 负责策略/区域/预算分配，BO 负责连续候选选择。
```

## 方法原则: 不把问题退化成权重调参

这个项目后续不应把每一次失败都改写成一个新的 reward 权重。更优先的顺序是：

```text
1. 先判断失败来自目标设定、边界条件、参数化还是物理机制。
2. 能用机制语法/参数化表达的约束，不优先写成 reward penalty。
3. reward 主要用于评价候选优劣，不承担所有物理先验。
4. 对不同目标形状尽量复用同一套机制设定，而不是重调一组权重。
```

例如，如果希望片材表现为“panel 区域整体转动、hinge 区域集中折弯”，优先在设计表示里
定义 `panel/transition/hinge` 的自由度和可变范围，而不是给某个三角波单独加一个
“别乱弯”的临时惩罚项。只有连通性、材料体积分数、过大应变这类通用物理限制，才适合
进入 feasibility check 或 reward 项。

## 新增: FACT / hinge-panel 机制引导版本

早期 CPPN 或 segmented hinge 表示虽然能搜索到形状，但空洞分布缺少明确物理语义：

```text
为什么这里有孔？
为什么平直区也参与变形？
为什么折弯应该集中在哪里？
```

为了解决这个可解释性问题，新增了 FACT-inspired 的机制语法：

```text
parameterization = fact_hinge_panel
```

它把结构先解释成：

```text
protected panel  # 前段/功能区，尽量保持完整和平直
panel            # 低曲率区域，默认保持完整材料
transition       # 过渡区，允许少量柔化
hinge            # 目标曲率峰附近，允许明显空洞/柔性铰链
```

也就是说，空洞不再是完全自由生长，而是受目标曲率和功能区约束：

```text
目标曲率大 -> 允许形成 hinge
目标曲率小 -> 保持 panel
flat prefix -> protected panel，不允许开孔
```

对应脚本：

```bash
./scripts/run_fact_mcts_bo_bandit.sh
```

对应配置：

```text
configs/triangle_wave_fact_hinge_panel.json
```

这个第一版 FACT 结果暴露了两个问题：

```text
hinge 区域容易被硬切成单列
磁化方向仍然逐 segment 独立，可能出现不物理的相邻突变
```

因此新增了更适合作为后续主线的 smooth FACT 版本：

```text
parameterization = fact_smooth_hinge_panel
```

对应脚本：

```bash
./scripts/run_fact_smooth_mcts_bo_bandit.sh
```

对应配置：

```text
configs/triangle_wave_fact_smooth_hinge_panel.json
```

这个版本参考 FACT/柔顺机构和磁软材料连续磁化编码的思路，把搜索空间改成：

```text
连续 Mtheta/Mphi 控制场
+ 有宽度的 hinge band
+ protected prefix 的一致磁化基调
+ 外磁场强度 B_magnitude
```

它的目标不是继续调三角波专用权重，而是把“可制造、可解释”的物理先验放进参数化里：

```text
平直面板区域 -> 磁化方向连续，不允许随机反向突变
过渡区域 -> 允许逐渐变化
铰链区域 -> 允许更强变化，但必须分布在一段 hinge band 内
```

这个版本仍然使用：

```text
MCTS/UCB 选择离散搜索路径
BO/surrogate 选择连续参数
Voxelyze 做真实仿真
```

但被搜索的对象更接近物理机构参数：

```text
panel/hinge 机制角色
hinge 强度 / hole ratio
连续/平滑磁化方向
外磁场强度 B_magnitude
```

如果实验目标是单纯 triangle wave，而不是“先平直一段再进入 triangle wave”，应使用
无 protected 前缀的配置：

```bash
./scripts/run_no_protected_planar_passive_mcts_bo.sh
```

对应目标设置为：

```text
target.kind = triangle_wave
target.flat_prefix_fraction = 0.0
```

此时只固定 `x=0` 位置，不再人为要求前 1/6 长度保持平直。

若 no-protected 版本仍然出现连续圆弧式过弯，而目标更像“直线 panel + 局部折点”，
应使用更严格的 articulated panel-hinge 语法：

```bash
./scripts/run_articulated_panel_hinge_mcts_bo.sh
```

这个版本会先从目标曲线中识别低曲率 panel 和高曲率 hinge，但这些角色只是先验，不是固定标签。
每个 segment 会在搜索中学习自己更像 `panel / transition / hinge`。学成 panel 的区域默认是完整的
被动材料；学成 transition/hinge 的区域才允许主动磁化和空洞柔化。这样直角/大角度折弯来自
可学习的机制语法，而不是给圆弧额外加一个专用惩罚权重。

## 交互式结果 UI

每次保存 best design 时，结果目录会生成：

```text
best_viewer.html
```

这个文件可以直接用浏览器打开，不需要重新运行 Python。它会显示：

```text
最终三维体素点云
目标点
hole / panel / hinge 的机制颜色
每个 segment 聚合后的磁化方向箭头
```

UI 中有按钮可以：

```text
显示/关闭磁化箭头
显示/关闭目标点
拖拽或滑条绕 z 轴旋转观察
```

为了避免箭头太密，磁化方向不是每个体素画一个，而是按 segment 聚合成平均箭头。

当前版本已经能跑通：

```text
CPPN 生成 material/hole + Mtheta + Mphi
-> Voxelyze 仿真
-> shape error
-> UCB bandit 更新
```

但它还是一个简化模型。后续计划按下面顺序扩展。

### 主学习目标

后续学习框架不应只预测一个标量 fitness。核心设想是让响应模型显式学习：

```text
material field + magnetization field + external magnetic field
-> target edge deformed curve z(x)
```

这样模型需要看到并预测：

```text
哪里翘高
哪里下弯
峰和谷出现在哪里
当前预测曲线相对目标曲线哪一段有误差
```

在此基础上，再用不确定性感知的主动推荐策略选择下一批 Voxelyze 仿真候选，并让候选生成/变异优先调整误差区域对应的材料拓扑、磁化方向或磁力矩分布。目标是让模型学习磁软片的局部变形响应，而不只是给设计打一个总分。

### 1. 加材料分布/空洞拓扑

当前已经加入第一版空洞拓扑：

```text
CPPN 输出 material logit
material logit > threshold -> 有材料
material logit <= threshold -> 空洞
```

目前仍然是单一材料，后续要继续加入：

```text
不同材料区域
体积分数约束
结构连通性约束
最小/最大材料占比
```

这一步会让模型更接近 MAP-Elites 原代码中的 morphology/topology 搜索。

### 2. 加 3D 磁化方向

当前主要使用近似的 2D 磁化方向：

```text
磁化方向主要在 x-z 平面
my 基本不参与
```

后续要扩展为完整三维磁化：

```text
M = [Mx, My, Mz]
theta / phi 连续优化
允许宽度方向扭转和更复杂空间变形
```

这样才能处理真正的二维薄片/三维形变目标，而不是主要让一条边弯成波形。

### 3. 加外磁场方向优化

当前磁场固定：

```text
B = [0, 0, 0.03]
```

后续可以把外磁场也作为优化变量：

```text
B 的方向
B 的幅值
多阶段/open-loop 磁场序列
```

这样设计变量就不只是材料内部磁化，还包括驱动策略。

### 4. 加 batch bandit 并行评估

当前流程是：

```text
每轮 UCB 选择 1 个设计
跑 1 次 Voxelyze
更新 surrogate
```

后续改为：

```text
每轮选择 q 个设计
并行跑 q 个 Voxelyze 进程
一次性更新 surrogate
```

也就是：

```text
batch UCB / q-UCB / parallel bandit
```

这不会减少单次 Voxelyze 的物理仿真时间，但可以显著减少墙钟时间。

## 相比 MAP-Elites 仍然缺少什么

和原论文 MAP-Elites 流程相比，当前 bandit 版本还缺少这些能力：

```text
1. 多样性 archive
```

MAP-Elites 会在不同 BC 格子里保存精英个体，例如体积分数、平均磁化方向、COM、strain energy 等。当前 bandit 只追踪单个 best design。

```text
2. 更成熟的 CPPN/NEAT 间接编码
```

当前已经有固定架构 CPPN，但还不是原项目那种可变拓扑 CPPN/NEAT。原项目可以进化网络节点、连接和激活函数；当前 bandit 版本优化的是固定 CPPN 的权重参数。

```text
3. morphology + magnetization 联合优化
```

当前已开始同时优化空洞拓扑和磁化方向，但材料类型仍然单一，拓扑约束也还比较弱。MAP 原代码在 morphology 搜索、体积分数约束、行为多样性上更完整。

```text
4. 多材料/SMP/主动被动区域
```

当前只有一种磁软材料。原项目支持多材料、不同模量、不同磁性强度以及 SMP 相关设置。

```text
5. 更复杂任务目标
```

当前只做 triangleWave 形状匹配。原项目还有跳跃、行走、最大力、最大 COM 高度、最小体积等任务。

```text
6. NN surrogate 辅助变异
```

当前 surrogate 是 GP-UCB 思路。原项目有 NN 数据集、NN 训练曲线和 NN-guided mutation 机制。

因此，本项目当前更适合作为：

```text
固定/半固定结构下的 sample-efficient inverse design baseline
```

后续如果加入拓扑、3D 磁化、磁场优化和 batch 评估，就可以逐步接近甚至形成区别于 MAP-Elites 的新方法。
