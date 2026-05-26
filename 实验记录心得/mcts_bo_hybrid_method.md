# 第三阶段：为什么从局部 UCB 走向 MCTS-BO

> 这一份专门讲第三阶段的逻辑：  
> 第二阶段的局部 UCB 已经能做“选哪个 segment、选什么 action”，但如果把所有组合都铺平成 arm，数量会迅速变多，而且离散选择和连续参数会混在一起。  
> 因此我进一步引入 MCTS 做分层决策，用 BO / surrogate 处理连续参数，用 Voxelyze 做真实仿真校准。

---

## 1. 先说明：UCB 本身没有错

UCB 的核心思想仍然是有价值的。

它要解决的问题是：

```text
我应该继续尝试过去有效的策略，
还是探索那些还没充分尝试过的策略？
```

在我的磁软材料设计问题里，UCB 可以帮助算法判断：

```text
哪类修改过去更有效？
哪类修改还没充分试过？
下一轮应该优先尝试哪种方向？
```

所以第三阶段不是说 UCB 不行，而是说：

```text
单层 UCB 不够用了
```

因为第二阶段以后，决策对象变复杂了。

---

## 2. 第二阶段局部 UCB 做到了什么

在第二阶段，我已经不再只看一个全局 reward。

我把薄片沿 x 方向切成多个 segment，然后让算法判断：

```text
哪个 segment 误差大？
这个 segment 应该做什么操作？
```

例如可以有这些动作：

```text
theta_flip
phi_up
phi_down
hole_up
hole_down
B_up
B_down
mixed_refine
```

这样，Bandit 的 arm 可以被理解成：

```text
segment + action
```

例如：

```text
segment 3 + phi_up
segment 3 + hole_down
segment 7 + theta_flip
segment 10 + mixed_refine
```

这一步相比最早的全局 UCB 已经进步很多，因为它开始有局部诊断能力。

它不再只问：

```text
这个设计整体好不好？
```

而是开始问：

```text
哪一段不好？
对这一段做哪种操作可能有帮助？
```

---

## 3. 第二阶段出现的新问题：arm 数量爆炸

但是，局部 UCB 很快遇到一个问题：

```text
segment × action 的组合太多
```

假设有 36 个 segment，每个 segment 有 8 种 action，那么仅仅是：

```text
segment + action
```

就已经有：

```text
36 × 8 = 288 个 arm
```

如果继续把连续参数也展开进去，数量会更夸张。

例如：

```text
segment 3 + phi_up + 5°
segment 3 + phi_up + 10°
segment 3 + phi_up + 20°
segment 3 + hole_up + 0.03
segment 3 + hole_up + 0.06
segment 3 + B_up + 0.005T
segment 3 + B_up + 0.015T
```

这样 arm 会变成：

```text
segment × action × 参数幅度 × 候选生成方式
```

数量会非常大。

这会导致两个问题。

第一，很多 arm 试不到足够次数，UCB 的统计不稳定。

第二，所有组合被平铺成一层以后，算法不知道这些选择之间其实有层级关系。

---

## 4. 第二阶段的另一个问题：上下文被混在一起

单层 UCB 会把所有 arm 当成平级选项。

例如：

```text
left + phi_refine
left + hole_refine
center + phi_refine
center + hole_refine
right + field_refine
global + field_sweep
```

如果全部平铺，它们只是很多个独立 arm。

但实际上，这些选择之间有结构：

```text
先决定改哪个区域
再决定用哪类操作
再决定连续参数怎么取
```

例如：

```text
high_error 区域里 phi_refine 可能有效
但 global 情况下 field_sweep 可能更有效
left 区域加孔可能容易破坏结构
center 区域改磁化可能更安全
```

这些都是“上下文相关”的信息。

如果只用单层 UCB，算法很难自然表达：

```text
某个 action 在某个 region 下有效
但在另一个 region 下无效
```

---

## 5. 所以为什么需要 MCTS

MCTS 的作用不是替代 UCB。

更准确地说：

```text
UCB 是选择规则
MCTS 是组织选择的树
```

没有 MCTS 时：

```text
UCB 在一大堆平铺 arm 里直接选
```

有 MCTS 时：

```text
UCB 在树的每一层选
```

MCTS 把复杂决策拆成多层：

```text
第一层：这轮主要改哪个区域？
第二层：在这个区域上用什么操作？
第三层：这个操作下生成哪些连续候选？
```

这样就不是在几百个 arm 里平铺选择，而是按层级逐步决策。

---

## 6. 一个直观类比

单层 UCB 像是在一个巨大菜单里直接点菜。

菜单上可能有几百个选项：

```text
左侧改磁化 + 小扰动
左侧改磁化 + 大扰动
左侧改空洞 + 小扰动
中间改磁化 + 小扰动
右侧调磁场 + field sweep
...
```

每个组合都是一个平级选项。

MCTS 更像是：

```text
先选菜系
再选做法
最后选具体菜
```

对应到我的问题就是：

```text
先选区域
再选操作类型
再选连续参数候选
```

这样更符合这个问题本身的结构。

---

## 7. MCTS 在我的方法里具体怎么分层

当前我把搜索树粗略分成两层离散决策。

### 7.1 第一层：选择 region

第一层决定这轮主要关注哪个区域：

```text
global
high_error
left
center
right
```

含义分别是：

```text
global: 做整体扰动或全局调整
high_error: 优先处理当前误差最大的区域
left: 重点处理左侧区域
center: 重点处理中间区域
right: 重点处理右侧区域
```

这一步回答的是：

```text
这轮应该改哪里？
```

### 7.2 第二层：选择 operator

第二层决定在这个区域上采用哪类操作：

```text
random_explore
elite_global_mutation
local_phi_refine
local_hole_refine
local_mag_flip
field_refine
field_sweep
mixed_local_refine
```

这一步回答的是：

```text
这轮应该怎么改？
```

---

## 8. 为什么连续变量不放进 UCB，而交给 BO

选择 region 和 operator 是离散决策。

例如：

```text
region = high_error
operator = local_phi_refine
```

但具体怎么改，是连续参数问题。

例如：

```text
Mphi 改多少？
hole ratio 改多少？
B_magnitude 取多少？
```

这些连续变量如果也离散成 arm，会造成 arm 数量继续膨胀。

例如磁场强度可以是：

```text
0.030T
0.031T
0.032T
...
0.090T
```

如果每个值都当成 arm，就很不经济。

连续变量更适合由模型来优化。

所以我把连续部分交给 BO / surrogate：

```text
MCTS / UCB：决定离散策略
BO / surrogate：筛选连续参数
Voxelyze：验证真实效果
```

这就是为什么第三阶段不是单纯 MCTS，而是 MCTS-BO。

---

## 9. BO / surrogate 在这里做什么

BO / surrogate 的作用不是最终决定结果，而是帮我减少昂贵仿真次数。

例如 MCTS 选中了：

```text
region = high_error
operator = local_phi_refine
```

那么算法可以在这个策略下生成很多连续候选：

```text
Mphi_i + 0.05
Mphi_i - 0.05
Mphi_i + 0.10
Mphi_i - 0.10
Mphi_i + random perturbation
```

如果全部送进 Voxelyze，会很慢。

所以 surrogate 先根据已有真实仿真数据，预测哪些候选更可能好。

然后只挑少量候选进入 Voxelyze。

可以理解为：

```text
MCTS 负责决定搜索方向
BO 负责在这个方向下挑具体参数
Voxelyze 负责最终验货
```

---

## 10. BO 和原论文 NN 都是代理模型，但作用不完全一样

这里容易混淆的一点是：

```text
原论文里的 NN 是 surrogate
我这里的 BO / surrogate 也是 surrogate
```

它们确实都属于“代理模型”，核心目的都是：

```text
用便宜的模型预测昂贵仿真的结果，
从而减少 Voxelyze 真实仿真的次数。
```

但是它们在优化流程里的角色不一样。

---

### 10.1 原论文 NN 的主要作用

原论文中的 NN 更像是一个“快速评分器”。

它学习的是：

```text
设计参数  ->  真实仿真得到的 fitness
```

也就是：

```text
给我一个磁化/材料结构设计，
NN 尽量预测它的 shape error 或 fitness 会是多少。
```

这样做的好处是：

```text
真实仿真很慢，
NN 前向传播很快。
```

所以可以先用 NN 对很多候选设计做便宜预测，再把比较有希望的候选送进 Voxelyze。

但它的问题是：

```text
NN 通常主要输出一个预测值，
它更擅长“估计这个设计好不好”，
但不天然告诉我“下一步最值得试哪里”。
```

也就是说，原 NN 更偏向：

```text
prediction model
```

它能帮忙评估候选，但搜索方向仍然主要依赖 MAP-Elites / 变异 / 筛选机制。

这也是我之前观察到的现象：

```text
NN 曲线可能很早收敛，
但 MAP-Elites 仍然需要很多轮继续变异和真实仿真。
```

原因是 NN 学会了已有数据里的映射关系，并不等于优化器已经知道如何高效跳到目标形状。

---

### 10.2 BO 的主要作用

BO 也有 surrogate，但它不只是预测。

BO 的核心是：

```text
surrogate model + acquisition function
```

也就是：

```text
先用代理模型预测候选表现，
再根据“不确定性”决定下一次最值得真实仿真的点。
```

如果用高斯过程来理解，BO 通常会同时给出两个东西：

```text
mean: 这个候选预计有多好
uncertainty: 我对这个预测有多不确定
```

然后 acquisition function 会综合两件事：

```text
exploitation: 预测结果好的地方继续试
exploration: 不确定但可能有潜力的地方也要试
```

一个直观形式可以写成：

```text
score = 预测收益 + 探索奖励
```

所以 BO 不只是问：

```text
这个设计预测好不好？
```

它还会问：

```text
这个设计值不值得我花一次昂贵仿真去确认？
```

这就是 BO 相比普通 NN surrogate 更适合主动搜索的地方。

---

### 10.3 为什么我这里更适合用 BO 处理连续变量

在我的 MCTS-BO 框架里，设计空间被拆成两类：

```text
离散决策：改哪个区域、用什么操作
连续变量：Mtheta / Mphi 改多少、hole ratio 取多少、B magnitude 取多少
```

离散决策适合放在 MCTS 树上，用 UCB 选择。

连续变量不适合全部离散成 arm。

例如磁场强度如果从 0.03T 到 0.09T，每隔 0.001T 一个候选，就会有很多选择。

如果再乘上不同 segment、不同 action，arm 数量会再次爆炸。

所以我把它们分工成：

```text
MCTS / UCB：决定这轮改哪里、用哪类操作
BO：在这个操作下找更合适的连续参数
Voxelyze：真实仿真验证
```

这样 BO 的优势就比较明确：

```text
它不是替代 MCTS，
而是在 MCTS 选定方向后，
更聪明地挑具体连续参数。
```

---

### 10.4 BO 相比原 NN surrogate 的优点

BO 在我这个问题里的优点主要有四个。

第一，BO 更适合小样本。

Voxelyze 很慢，不可能一开始就有大量真实数据。NN 通常更依赖数据量，而 BO 本来就是为“昂贵实验、小样本搜索”设计的。

第二，BO 会显式考虑不确定性。

NN 如果只输出一个 fitness 预测，很容易过度相信自己。BO 会把“不确定但可能有潜力”的地方也纳入考虑，这对跳出局部最优更有帮助。

第三，BO 直接服务于“下一次实验选哪里”。

NN 更像评分器，BO 更像实验规划器。它的目标不是把所有点都预测准，而是尽量用少数真实仿真找到更好的点。

第四，BO 更适合嵌入 MCTS 的叶节点。

MCTS 已经把大问题拆成了一个局部子问题，例如：

```text
high_error 区域 + local_phi_refine
```

在这个局部子空间里，连续参数维度会变小，BO 更容易发挥作用。

---

### 10.5 BO 也不是万能的

BO 的限制也要说明清楚。

如果连续维度太高，BO 也会变慢、变不稳定。

如果设计参数和结果之间关系特别不光滑，BO 的 surrogate 也可能预测不好。

如果前面的离散决策方向选错了，BO 只能在错误方向里精修，不能凭空救回来。

所以我的设计不是：

```text
只靠 BO 解决全部问题
```

而是：

```text
MCTS 管离散规划
BO 管连续精修
Voxelyze 管真实验证
archive 管历史经验积累
```

---

### 10.6 一句话对比

可以这样总结：

```text
原论文 NN：
主要是学习 design -> fitness，用来快速预测候选表现。

BO：
也是代理模型，但更强调“不确定性 + 下一次实验选择”，
用来决定哪些连续参数最值得送进真实仿真。
```

所以在我的框架里：

```text
NN 更像便宜评分器，
BO 更像主动实验规划器。
```

---

## 11. 一次 MCTS-BO 搜索流程

一次完整流程可以写成：

```text
Step 1: archive 中已有若干真实仿真过的候选设计

Step 2: MCTS 第一层用 UCB 选择 region
        例如 high_error

Step 3: MCTS 第二层用 UCB 选择 operator
        例如 local_phi_refine

Step 4: 在 high_error + local_phi_refine 下生成一批连续候选
        例如不同 Mphi 扰动幅度

Step 5: BO / surrogate 预测候选潜力
        选择少数最值得真实仿真的候选

Step 6: Voxelyze 真实仿真
        得到真实形变和 shape_error

Step 7: 用真实结果更新 archive

Step 8: 用真实结果更新 surrogate

Step 9: 用真实结果更新 MCTS 路径收益
```

这样下一轮算法就会更知道：

```text
哪类 region/operator 路径更值得继续尝试
```

---

## 12. MCTS-BO 和前两步的关系

可以这样理解三阶段的关系。

### 12.1 第一阶段：全局 UCB

问题形式是：

```text
完整设计作为 arm
整体 shape_error 作为 reward
```

优点是简单，能跑通主动搜索。

问题是反馈太粗。

### 12.2 第二阶段：局部 segment UCB

问题形式是：

```text
segment + action 作为 arm
local / neighbor / remote feedback 作为 reward
```

优点是开始有局部诊断能力。

问题是 arm 数量变多，而且连续变量不好处理。

### 12.3 第三阶段：MCTS-BO

问题形式是：

```text
MCTS 分层选择离散策略
BO 优化连续参数
Voxelyze 做真实仿真
```

优点是：

```text
避免 arm 平铺爆炸
保留 region/operator 的层级结构
把离散决策和连续优化分开
更适合混合参数设计空间
```

---

## 13. 当前 MCTS-BO 的实验结果

当前 MCTS-BO 结果归档在：

```text
magnetic_sheet_bandit/results/archive/mcts_bo/
```

包括：

```text
mcts_bo_run_001
mcts_bo_run_002
mcts_bo_run_003
```

其中：

```text
mcts_bo_run_003
```

是目前效果最好的一次。

它的结果是：

```text
shape_error = 0.014728
B_magnitude = 0.071741
```

相比早期 UCB、local、multi-local，`mcts_bo_run_003` 有明显改进：

- 整体三角波趋势更清楚；
- 没有明显反卷；
- 没有之前的假断裂点云；
- 外磁场强度被搜索到合适范围；
- 说明 MCTS-BO + warm start + B 优化路线是有效的。

---

## 14. 这个阶段还暴露了什么问题

虽然 `mcts_bo_run_003` 已经明显进步，但仍然存在一个问题：

```text
前段 flat prefix 到第一个下折之间是连续斜下去的
不是保持平直后集中折弯
```

这说明当前优化器为了降低整体误差，让本来应该保持平直的前段也参与了变形。

这个问题不应该简单用“加大三角波权重”解决。

更合理的是加入功能区约束：

```text
prefix flatness constraint
```

也就是：

```text
前段 z 偏移不能太大
前段 slope 不能太大
前段开孔不能太多
```

这样更符合实际设计逻辑。

---

## 15. 一句话总结

第三阶段的核心逻辑是：

```text
第二阶段 UCB 已经能选择 segment 和 action，
但 segment × action × 连续参数 的组合太多，
单层 UCB 会出现 arm 爆炸和上下文混乱。

所以我用 MCTS 把离散决策分层，
用 UCB 在树上选择 region 和 operator，
再用 BO / surrogate 优化连续参数，
最后用 Voxelyze 做真实仿真校准。
```

更短地说：

```text
UCB 是选择规则，
MCTS 是分层决策框架，
BO 是连续参数优化器，
Voxelyze 是真实物理验证器。
```

---

# 给 ChatGPT / 生图模型的中文展示图 Prompt

请生成一张中文科研汇报用流程示意图，主题是“从局部 UCB 到 MCTS-BO 的磁软材料主动搜索框架”。画面风格简洁、学术、适合 PPT，白色背景，蓝色和橙色为主色，使用流程图和分层树结构结合。

图中分为三层：

第一层标题：“为什么单层 UCB 不够”。左侧画一个平铺的大 arm 列表，标注“segment × action × 参数幅度”，下面写“arm 数量爆炸、上下文混乱”。可以画很多小方块代表 arm，例如“seg3+phi_up+5°”“seg3+hole_up+0.06”“right+field_refine”等。

第二层标题：“MCTS 分层离散决策”。中间画一棵搜索树。根节点写“当前 archive 中的候选设计”。第一层分支写“选择区域：global / high_error / left / center / right”。第二层分支写“选择操作：phi_refine / hole_refine / mag_flip / field_refine / mixed_refine”。在树的分支旁边标注“每一层用 UCB 平衡 exploration 与 exploitation”。

第三层标题：“BO 优化连续参数 + Voxelyze 真实校准”。右侧画从叶节点出来的一批候选点，标注“连续参数候选：Mphi、hole ratio、B magnitude”。接着画一个 BO / surrogate 模块，文字写“预测候选潜力，筛选少量设计”。然后箭头指向 Voxelyze 仿真模块，文字写“真实物理仿真 oracle”。最后箭头返回 archive 和 MCTS 树，标注“更新 archive、surrogate、MCTS reward”。

图底部放一句总结：

“UCB 是选择规则，MCTS 是分层决策框架，BO 负责连续参数优化，Voxelyze 负责真实物理验证。”

要求所有文字为中文，字体清晰，结构从左到右，逻辑顺序明确，不要使用复杂背景，不要使用卡通风格。
