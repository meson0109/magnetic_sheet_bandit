# 第二阶段：局部 Reward 与 Segment 操作

> 这一份主要讲第二阶段的想法：  
> 不再把一个完整设计只压缩成一个全局 reward，而是把薄片沿 x 方向分成多个 segment，让算法判断“哪一段出了问题”和“这一段应该怎么改”。  
> 这一步是从全局 UCB 走向局部诊断的重要转变。

---

## 1. 为什么需要局部 reward

在第一阶段的全局 UCB 中，每次仿真只返回一个整体分数：

```text
reward = -shape_error
```

这个分数可以告诉我：

```text
这个设计整体好不好
```

但它不能告诉我：

```text
到底是哪一段出了问题？
哪个峰不够高？
哪个谷过深？
哪里发生了反卷？
哪里应该加空洞？
哪里应该改磁化方向？
```

对于三角波、正弦波、局部凹陷这类目标形状来说，局部信息非常重要。

例如目标是 triangle wave 时，仿真结果可能出现：

```text
前段太早下弯
第一个谷不够深
第二个上折没有起来
末端为了贴近目标反向卷曲
```

如果只看整体 shape error，算法可能会找到一些“投机”的局部最优。

例如：

```text
末端反卷起来贴近目标点
某一个折弯被过度优化
其他区域被牺牲
局部断裂但整体点云距离还不算太差
```

所以我希望把全局误差拆开，让算法更明确地知道：

```text
哪里错了
应该优先改哪里
改完以后局部是否真的变好
有没有破坏其他区域
```

---

## 2. 把薄片分成多个 segment

我的结构是一个二维薄片，可以沿 x 方向切成多个 segment。

例如：

```text
segment 0
segment 1
segment 2
...
segment N
```

每个 segment 对应薄片上的一个局部区域。

这样就可以把原来的整体设计问题拆成局部问题：

```text
第 i 段现在误差大不大？
第 i 段应该改磁化方向还是改空洞？
第 i 段改完以后，邻近段有没有一起改善？
第 i 段改完以后，远处区域有没有被破坏？
```

这一步的意义是：

```text
让算法开始从“整体评分”走向“局部诊断”
```

---

## 3. 局部误差诊断怎么做

每次 Voxelyze 仿真后，我会得到最终点云。

然后把仿真后的目标边缘和目标曲线进行对比。

例如：

```text
x=0: 仿真 z 和目标 z 差多少
x=1: 仿真 z 和目标 z 差多少
x=2: 仿真 z 和目标 z 差多少
...
```

这样可以得到一个沿 x 方向的误差分布：

```text
position_error_profile
```

然后把这个误差分布按照 segment 进行平均。

例如：

```text
segment 0: 平均误差 0.02
segment 1: 平均误差 0.04
segment 2: 平均误差 0.15
segment 3: 平均误差 0.08
```

如果 segment 2 的误差最高，说明这一段可能是当前最需要处理的区域。

这一步和原 MAP-NN 的区别在于：

原方法更多是整体 fitness 驱动，而我希望进一步利用局部误差信息。

---

## 4. 把“segment + action”定义成 arm

在这一阶段，Bandit 的 arm 不再是一个完整设计。

我把 arm 定义成：

```text
某个 segment + 某种局部操作
```

例如：

```text
arm 1: segment 3 + theta_flip
arm 2: segment 3 + phi_up
arm 3: segment 3 + phi_down
arm 4: segment 3 + hole_up
arm 5: segment 3 + hole_down
arm 6: segment 3 + mixed_refine
```

这里的关键是：

```text
Bandit 不直接决定完整设计
而是决定这一轮优先改哪里、用哪类操作改
```

这样搜索空间比“完整设计作为 arm”小很多，也更容易解释。

---

## 5. 局部 action 分别代表什么

局部操作可以分成几类。

### 5.1 改磁化方向

例如：

```text
theta_flip
phi_up
phi_down
phi_big_up
phi_big_down
```

这类操作的作用是改变该 segment 在外磁场下受到的局部力矩方向。

简单说：

```text
它决定这一段更倾向于往哪个方向扭
```

### 5.2 改空洞 / hinge

例如：

```text
hole_up
hole_down
```

这类操作的作用是改变该 segment 的局部柔顺性。

简单说：

```text
它决定这一段是不是更容易弯
```

### 5.3 改外磁场

例如：

```text
B_up
B_down
B_big_up
B_big_down
```

这类操作不是局部材料操作，而是全局驱动操作。

它会改变整个结构受到的磁驱动力矩强度。

### 5.4 mixed refine

有些时候单独改磁化方向或单独改空洞不够，所以可以做混合操作：

```text
同时小幅改变局部磁化方向和空洞参数
```

---

## 6. 用 UCB 选择 segment 和 action

每一个 segment-action 都会记录：

```text
尝试次数
平均收益
```

UCB 打分仍然是：

```text
score = 平均收益 + 探索奖励
```

但是这里的平均收益不再只是整体 shape error 的改善，而是可以包含局部反馈。

例如：

```text
segment 3 + phi_up
```

过去尝试过 6 次，平均能让 segment 3 的局部误差下降 0.03。

```text
segment 3 + hole_up
```

过去尝试过 2 次，虽然数据少，但探索奖励较高。

那么 UCB 会在“过去有效”和“还没充分试过”之间平衡。

---

## 7. 局部 reward 怎么定义

最简单的局部 reward 可以定义为：

```text
local_gain = 改动前该 segment 的误差 - 改动后该 segment 的误差
```

如果 local_gain > 0，说明这个 segment 变好了。

但只看 local_gain 仍然不够。

因为一个局部动作可能会：

```text
让当前 segment 变好
但让邻近 segment 变差
或者让远处区域反卷
或者破坏材料拓扑
```

所以我进一步考虑多项反馈。

---

## 8. Multi-local：多目标局部反馈

为了避免只优化一个局部，我把反馈拆成多个部分。

### 8.1 local gain

当前被操作 segment 的误差是否下降。

```text
local_gain = 当前 segment 的误差改善
```

### 8.2 neighbor gain

邻近 segment 是否也跟着改善。

```text
neighbor_gain = 左右相邻 segment 的误差改善
```

这很重要，因为软材料是连续体，一个局部动作通常会影响附近区域。

### 8.3 remote damage

远处区域是否被破坏。

```text
remote_damage = 非邻近区域误差是否明显变差
```

如果某个局部动作让当前 segment 变好，但让远处严重变差，就不应该被认为是好动作。

### 8.4 topology gain

材料拓扑是否更合理。

例如：

```text
是否出现局部断裂
是否出现过深切口
是否材料量太低
是否某一段被切得太弱
```

这个反馈用于防止算法通过破坏结构来降低局部误差。

### 8.5 slope / order 信息

对于形状曲线来说，除了点的位置，斜率趋势也很重要。

例如三角波不是随便上下摆，而是有明确的上升段、下降段和转折区域。

所以还可以看：

```text
局部 slope 是否朝目标方向改善
局部顺序有没有变乱
是否出现反卷
```

---

## 9. 一次局部 bandit 更新流程

一次局部搜索大概是：

```text
Step 1: 当前有一个 best 或 archive 中的候选设计
Step 2: 计算每个 segment 的局部误差
Step 3: UCB 选择一个 segment 和 action
Step 4: 对该 segment 应用这个 action
Step 5: 得到一个新候选设计
Step 6: Voxelyze 真实仿真
Step 7: 计算 local gain / neighbor gain / remote damage / topology gain
Step 8: 更新这个 segment-action 的平均收益和尝试次数
```

这一步和第一阶段最大的区别是：

```text
第一阶段问：这个完整设计好不好？
第二阶段问：这次局部修改有没有解决对应局部问题？
```

---

## 10. 代表结果

这一阶段的结果主要归档在：

```text
magnetic_sheet_bandit/results/archive/local/
magnetic_sheet_bandit/results/archive/multi/
```

local 阶段包括：

```text
local_run_001
local_run_002
local_run_003
local_run_004
local_run_005
```

multi-local 阶段包括：

```text
multi_local_run_001
multi_local_run_002
multi_local_run_003
multi_local_run_004
```

其中 `multi_local_run_003` 比较重要，因为它后续用于 B sweep，证明某些结构在合适磁场强度下确实可以产生比较好的目标形变。

---

## 11. 这一阶段的进步

相比第一阶段全局 UCB，这一阶段有几个明显进步。

第一，搜索对象更细。

```text
从完整设计
变成 segment + action
```

第二，反馈更有信息量。

```text
从一个全局 shape error
变成 local / neighbor / remote / topology 多项反馈
```

第三，更接近“模型真的知道哪里出了问题”。

因为算法可以根据局部误差优先选择高误差区域。

---

## 12. 这一阶段的局限

虽然 local / multi-local 比全局 UCB 更有针对性，但它仍然有明显问题。

### 12.1 容易陷入当前 best 附近

局部 bandit 通常是从当前 best 出发做小改动。

这会导致它容易在一个局部最优附近反复微调。

### 12.2 容易过度优化某一个折弯

例如当前第一个折弯误差最大，算法可能会不断尝试优化它。

结果可能变成：

```text
第一个折弯改善
第二个折弯消失
末端反卷补偿整体误差
```

### 12.3 局部动作不一定能跳出坏结构

如果当前结构的整体磁化分布或空洞分布方向已经不对，单纯局部小改动可能很难跳出来。

这说明需要更强的候选生成机制。

### 12.4 仍然缺少连续参数预筛选

Local bandit 决定“改哪里”和“怎么改”，但具体改多少仍然比较粗。

例如：

```text
phi 加 5 度还是 15 度？
hole 加 0.03 还是 0.1？
B 改到 0.06 还是 0.075？
```

这些连续参数需要更适合连续空间的优化器，例如 BO / surrogate。

---

## 13. 这一阶段的结论

局部 segment reward 阶段证明了：

```text
把形状误差拆成局部反馈是必要的
segment + action 比完整设计作为 arm 更有解释性
局部操作可以让算法更像是在诊断和修正
```

但它也说明：

```text
只靠局部 bandit 仍然容易陷入局部最优
需要结合全局策略选择和连续参数优化
```

所以后续我进一步发展为：

```text
MCTS / UCB 做高层策略选择
BO / surrogate 做连续候选预筛选
Voxelyze 做真实仿真 oracle
```

这就是第三阶段的 MCTS-BO。

