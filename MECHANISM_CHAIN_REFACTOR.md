# Mechanism-Chain Refactor

这次重构的目的：停止让全局 shape error 单独决定一切，先把三角波写成可解释的机械链。

## 为什么重构

旧 MCTS-BO 路线暴露了几个问题：

- 第一钝角长期贴合不好，尤其是平直前缀到第一段三角波的交界处。
- 过渡段会出现局部拧面、截面翻转、末端代偿。
- 旧 `target_edge_position` 指标能让边缘看起来贴近，但不能保证整片没有翻面。
- `voxel_position` 全点目标更严格，但如果动作空间仍然允许不合理自由度，模型仍会用局部扭曲凑目标。

所以这不是继续加轮次或调 reward 权重能解决的问题。需要把物理机制先写进参数化。

## 新逻辑

新增参数化：

```text
mechanism_chain_2d
```

新增运行方法：

```text
--method mechanism_chain
```

核心流程：

1. 先用 `shape_manifold.py` 将目标点云降维成形状流型描述：中心线、切线角、曲率/斜率突变和 feature points。
2. 根据 feature points 自动识别 hinge，其中平直前缀到三角波的第一个钝角会被显式识别。
3. 将整片分为 `panel / transition / hinge`。
4. panel 内磁化方向和磁化强度近似一致，避免每个体素乱搜。
5. hinge 区域主要承担转角和局部释放，磁化强度被压低，防止 hinge 自己乱施加力矩。
6. 对 2D 三角波目标，截面翻转直接判为机制非法，而不是额外加一个 reward 权重。

这个逻辑参考了三类降维思想：

- principal curves / shape skeleton：把点云压缩成中心线和局部几何特征；
- latent-space metamaterial design：把高维结构映射到低维可搜索空间；
- moving morphable components / voids：用显式几何组件替代体素级自由搜索。

具体文献见 `REFERENCES.md` 中 [19]-[24]。

## 当前默认配置

```text
configs/triangle_wave_mechanism_chain_2d_B0p030.json
scripts/run_mechanism_chain_2d_B0p030.sh
```

当前目标仍然是：

- `nx=96, ny=5, nz=1`
- `flat_then_triangle_wave`
- `flat_prefix_fraction=0.25`
- `B=0.03 T`
- `shape_metric=voxel_position`

在该配置下自动识别出的 hinge 为：

```text
x = 24, 42, 78
```

其中 `x=24` 是最关键的第一钝角。

## 重要原则

不要把所有失败都变成 reward 权重调参。

如果一个限制本质上是物理机制，例如 panel 应该近似刚性、hinge 应该承担转角、2D 目标不应该出现无意义截面翻转，就优先写进机制语法和参数化，而不是只在 reward 里惩罚。

## 下一步

1. 用 `mechanism_chain_2d` 跑完整 Voxelyze 结果，观察第一钝角是否比旧 MCTS-BO 稳定。
2. 如果第一钝角仍然不足，优先检查边界条件、panel 力矩方向和 hinge 宽度，而不是调 shape 权重。
3. 等 2D 三角波稳定后，再扩展到：
   - 宽度方向局部 hinge 模式；
   - 材料/非磁材料/空洞三类拓扑；
   - 3D 空间扭转目标；
   - 同一结构在不同磁场下呈现不同姿态。
