# mcts_bo_run_029 运行记录

运行目标：固定磁场 `B = 0.03`，运行 500 轮 MCTS-BO/局部点级反馈流程，重点观察空洞机制是否真正参与折弯。

## 关键结果

- 结果目录：`/home/mesonluuuu/lab/magnetic_sheet_bandit/results/mcts_bo_run_029`
- 交互查看：`best_viewer.html`
- 完成轮数：500/500
- 最优轮次：第 293 轮
- 最优动作：`region=worst_error`, `operator=bend_toward_target`
- 最优 `shape_error`：`0.027516751064209227`
- 最优 `reward`：`-0.027555128498535277`

相比上一轮 `mcts_bo_run_028` 的 `shape_error ≈ 0.04729`，这次数值上明显更好。

## 空洞机制

最终 best 中共有 480 个体素位点，其中 8 个为空洞：

- `x=41, y=3`
- `x=42, y=3`
- `x=77, y=1/2/3`
- `x=78, y=1/2/3`

这说明空洞机制确实被保留下来了，不是完全没有被模型使用。但从运行日志看，真正触发最优提升的顺序是：

1. 先由 `bend_toward_target` 把局部力矩方向调到更接近目标；
2. 再由 `hinge_side_rails` 在局部释放自由度，把误差从约 `0.02853` 降到约 `0.02770`；
3. 最终又由 `bend_toward_target` 微调到 `0.02752`。

所以当前结论不是“空洞没用”，而是：空洞必须和正确的局部力矩方向配合才有效。单独强行挖洞或大范围软化会破坏形状。

## 暴露的问题

1. `soften_local_hinge` 很不稳定，后半段多次把误差推到 `0.20+`，说明泛化软化不是好机制。
2. `random_explore` 经常触发 `missing_x_cross_section` 和 `segment_volume_ratio`，说明自由体素扰动容易破坏拓扑合法性。
3. `panel_bend_down / panel_bend_up` 有时接近最优，有时直接变坏，说明同一动作强烈依赖当前局部状态。
4. 后半程大量 `voxelyze_timeout`，说明有些候选在物理仿真上非常不稳定，应在机制语法层面避免，而不是仿真后再惩罚。
5. 仅看 `shape_error` 会有误导：best 的尾段仍有明显偏差，说明当前误差指标对局部大偏差有平均化/归一化稀释。

## 方法判断

这次结果支持一个更明确的方向：

不要把问题继续变成 reward 权重调参。下一步应该把搜索空间写成“局部物理机制语法”：

- panel 区域主要提供力矩；
- hinge 区域主要释放自由度；
- 空洞不能随机挖，而应来自有限的铰链模板；
- 每个局部点/局部段都需要知道自己的目标位移方向、当前误差方向和局部斜率误差；
- MCTS 选择“下一段用什么机制”，BO 只在这个机制内部微调连续参数。

## 参考过的相关方向

1. S. Yin 等，Physics-aware differentiable design of magnetically actuated kirigami for shape morphing. arXiv:2308.05054.  
   https://arxiv.org/abs/2308.05054

2. Co-design of materials, structures and stimuli for magnetic soft robots with large deformation and dynamic contacts. arXiv:2503.22767.  
   https://arxiv.org/abs/2503.22767

3. Topology Optimization and 3D printing of Large Deformation Compliant Mechanisms for Straining Biological Tissues. arXiv:2008.08902.  
   https://arxiv.org/abs/2008.08902

这些文献共同指向一个思路：结构拓扑、局部磁化和外部刺激应共同设计；空洞/切口不是单独优化变量，而应该作为可解释的柔性铰链或 kirigami 机制出现。
