# References

本文件用于记录 `magnetic_sheet_bandit` 项目中已经参考或计划参考的文献。格式先采用常见的编号制参考文献格式，后续写论文时可以再按目标期刊格式调整。

## Magnetic Soft Materials and Project Motivation

[1] T. Wei, R. Zhao, L. Fang, Z. Li, M. Yang, Z. Zhan, U. K. Cheang, and C. Hu, “Encoded Magnetization for Programmable Soft Miniature Machines by Covalent Assembly of Modularly Coupled Microgels,” *Advanced Functional Materials*, 2023, Art. no. 2311908. doi: 10.1002/adfm.202311908.  
Link: https://doi.org/10.1002/adfm.202311908

> 本项目的实验动机来源之一：SA-NHS/CS 模块化微凝胶、离散磁编码、可编程磁软机器。

[2] A. C. Karacakol, Y. Alapan, S. O. Demir, and M. Sitti, “Data-driven design of shape-programmable magnetic soft materials,” *Nature Communications*, vol. 16, Art. no. 2946, 2025. doi: 10.1038/s41467-025-58091-z.  
Link: https://doi.org/10.1038/s41467-025-58091-z

> 原始 data-driven 磁软材料设计论文。本项目参考其 Voxelyze 仿真流程、CPPN/MAP-Elites/NN 逆向设计思路，并尝试发展新的 MCTS-Bandit + BO 框架。

## Bandit, MCTS, and Bayesian Optimization

[3] P. Auer, N. Cesa-Bianchi, and P. Fischer, “Finite-time Analysis of the Multiarmed Bandit Problem,” *Machine Learning*, vol. 47, pp. 235-256, 2002.  
Link: https://doi.org/10.1023/A:1013689704352

> UCB / multi-armed bandit 的经典理论基础，用于解释 exploration-exploitation。

[4] L. Kocsis and C. Szepesvari, “Bandit Based Monte-Carlo Planning,” in *Machine Learning: ECML 2006*, Lecture Notes in Computer Science, vol. 4212, pp. 282-293, Springer, 2006.  
Link: https://doi.org/10.1007/11871842_29

> UCT / MCTS-UCB 的经典来源。本项目中 MCTS 树每层用 UCB 选择 region/operator。

[5] D. R. Jones, M. Schonlau, and W. J. Welch, “Efficient Global Optimization of Expensive Black-Box Functions,” *Journal of Global Optimization*, vol. 13, pp. 455-492, 1998.  
Link: https://doi.org/10.1023/A:1008306431147

> Bayesian Optimization / Efficient Global Optimization 的经典文献，用于昂贵黑箱函数优化。

[6] B. Shahriari, K. Swersky, Z. Wang, R. P. Adams, and N. de Freitas, “Taking the Human Out of the Loop: A Review of Bayesian Optimization,” *Proceedings of the IEEE*, vol. 104, no. 1, pp. 148-175, 2016.  
Link: https://doi.org/10.1109/JPROC.2015.2494218

> BO 综述文献，适合在方法背景中说明 BO 为什么适用于昂贵仿真和主动实验选择。

[7] W. Xu, Y. Jiang, B. Svetozarevic, and C. N. Jones, “Constrained Efficient Global Optimization of Expensive Black-box Functions,” arXiv:2211.00162, 2022.  
Link: https://arxiv.org/abs/2211.00162

> 后续可参考其 constrained BO 思路，将结构连通性、功能区平直约束、最大应变等作为昂贵约束纳入优化。

## Topology Optimization, Compliant Mechanisms, and Mechanism-Guided Design

[8] M. P. Bendsoe and O. Sigmund, *Topology Optimization: Theory, Methods, and Applications*. Berlin, Germany: Springer, 2003.  
Link: https://doi.org/10.1007/978-3-662-05086-6

> 拓扑优化基础参考。用于支撑“材料分布/空洞拓扑不应完全自由随机，而应受物理约束”的方法论。

[9] L. R. Alacoque, A. Bhattacharyya, and K. A. James, “Compliant Mechanism Synthesis Using Nonlinear Elastic Topology Optimization with Variable Boundary Conditions,” arXiv:2308.10858, 2023.  
Link: https://arxiv.org/abs/2308.10858

> 柔顺机构拓扑优化参考。对本项目的启发是：目标变形可以理解为 panel + hinge 机构，而不是无语义的自由孔洞分布。

[10] Y. Xie, J. Pinskier, L. Liow, D. Howard, and F. Iida, “A ‘MAP’ to Find High-performing Soft Robot Designs: Traversing Complex Design Spaces Using MAP-Elites and Topology Optimization,” arXiv:2407.07591, 2024.  
Link: https://arxiv.org/abs/2407.07591

> 将 MAP-Elites 与 topology optimization 结合，并通过可变 void regions 探索软机器人设计空间。可参考其“参数化 void region”思想，替代体素级随机空洞。

[11] J. B. Hopkins and M. L. Culpepper, “Synthesis of Multi-degree of Freedom, Parallel Flexure System Concepts via Freedom and Constraint Topology (FACT). Part I: Principles,” *Precision Engineering*, vol. 34, no. 2, pp. 259-270, 2010.  
Link: https://doi.org/10.1016/j.precisioneng.2009.06.008

> FACT 的原则性文献。对本项目的启发是：柔性结构应先定义希望释放/约束的自由度，再布置柔性单元，而不是让空洞在全域自由随机出现。

[12] J. B. Hopkins and M. L. Culpepper, “Synthesis of Multi-degree of Freedom, Parallel Flexure System Concepts via Freedom and Constraint Topology (FACT). Part II: Practice,” *Precision Engineering*, vol. 34, no. 2, pp. 271-278, 2010.  
Link: https://doi.org/10.1016/j.precisioneng.2009.06.007

> FACT 的实践性文献。对本项目的启发是：可以把磁软片看成 panel + flexure/hinge band 的组合，而不是无语义体素图案。

[13] S. Kirmse, L. F. Campanile, and A. Hasse, “Topology-optimization based design of multi-degree-of-freedom compliant mechanisms,” arXiv:2105.07894, 2021.  
Link: https://arxiv.org/abs/2105.07894

> 柔顺机构多自由度拓扑优化参考。对本项目的启发是：复杂形变可拆成多个局部/伪自由度，再用结构设计控制每个区域如何变形。

## Continuous Magnetization and Reprogrammable Magnetic Morphing

[14] X. Kuang, S. Wu, Y. Jin, Q. Ze, S. M. Montgomery, L. Yue, H. J. Qi, and R. Zhao, “Magnetic Dynamic Polymers for Modular Assembling and Reconfigurable Morphing Architectures,” arXiv:2011.07736, 2020.  
Link: https://arxiv.org/abs/2011.07736

> 强调复杂几何与磁化分布共同决定形变模式。对本项目的启发是：磁化编码应该作为一种可制造的空间分布，而不是每个体素独立随机翻转。

[15] Q. Ze, X. Kuang, S. Wu, J. Wong, S. M. Montgomery, R. Zhang, J. M. Kovitz, F. Yang, H. J. Qi, and R. Zhao, “Magnetic Shape Memory Polymers with Integrated Multifunctional Shape Manipulations,” arXiv:1909.13171, 2019.  
Link: https://arxiv.org/abs/1909.13171

> 磁化 profile 驱动快速可逆形变，并可通过材料状态实现形状锁定。对本项目的启发是：外磁场强度和磁化 profile 都应作为设计变量，但磁化 profile 需要具有空间连续性/区域一致性。

[16] Y. Bai, H. Wang, Y. Xue, Y. Pan, J.-T. Kim, X. Ni, T.-L. Liu, Y. Yang, M. Han, Y. Huang, J. A. Rogers, and X. Ni, “A dynamically reprogrammable metasurface with self-evolving shape morphing,” arXiv:2112.04631, 2021.  
Link: https://arxiv.org/abs/2112.04631

> 分布式驱动 + 反馈优化的形变表面。对本项目的启发是：对于片状结构，驱动/编码应具有区域组织和连续过渡，优化算法负责选择区域和参数，而不是让每个离散点完全独立。

## Interpretable Inverse Design and Metamaterials

[17] W. Chen, R. Sun, D. Lee, C. M. Portela, and W. Chen, “Generative Inverse Design of Metamaterials with Functional Responses by Interpretable Learning,” arXiv:2401.00003, 2023.  
Link: https://arxiv.org/abs/2401.00003

> RIGID: random-forest-based interpretable generative inverse design。对本项目启发是：可以用可解释 surrogate 分析 hinge 位置、hole ratio、B magnitude 等变量对形变的影响。

[18] S. Hong, K. Kim, W. Jung, W. Kim, N. Kim, and H. Lee, “Inverse Design of Mechanical Metamaterials Using a Point-Cloud-Based Deep Generative Model,” arXiv:2411.19681, 2024.  
Link: https://arxiv.org/abs/2411.19681

> 机械超材料点云生成式逆向设计参考。对本项目启发是：可以从单一 best design 走向机制族/设计簇分析，例如 one-hinge、two-hinge、distributed-bending 等。

## Shape Manifolds, Latent Spaces, and Explicit Low-Dimensional Geometry

[19] T. Hastie and W. Stuetzle, “Principal Curves,” *Journal of the American Statistical Association*, vol. 84, no. 406, pp. 502-516, 1989.  
Link: https://doi.org/10.1080/01621459.1989.10478797

> 主曲线/主曲面是“用低维几何对象表示高维数据”的经典思想。对本项目的启发是：目标点云不应直接作为高维优化对象，而应先提取中心线、切线、曲率峰和拐点。

[20] L. Wang, Y.-C. Chan, F. Ahmed, Z. Liu, P. Zhu, and W. Chen, “Deep Generative Modeling for Mechanistic-based Learning and Design of Metamaterial Systems,” arXiv:2006.15274, 2020.  
Link: https://arxiv.org/abs/2006.15274

> 使用 VAE 将复杂 metamaterial microstructure 映射到低维连续 latent space，并在 latent space 中进行设计。对本项目的启发是：把体素级材料/磁化搜索改成低维形状-机制变量搜索。

[21] D. Lee, Y.-C. Chan, W. W. Chen, L. Wang, A. van Beek, and W. Chen, “t-METASET: Tailoring Property Bias of Large-Scale Metamaterial Datasets through Active Learning,” arXiv:2202.10565, 2022.  
Link: https://arxiv.org/abs/2202.10565

> 利用 generative-model 学到的 shape descriptor 做 active learning 数据获取。对本项目的启发是：后续可把每次 Voxelyze 结果转为形状描述符/机制响应数据，而不是只保存一个全局 best。

[22] X. Guo, W. Zhang, and W. Zhong, “Topology Optimization Based on Moving Deformable Components: A New Computational Framework,” arXiv:1404.4820, 2014.  
Link: https://arxiv.org/abs/1404.4820

> Moving Morphable/Deformable Components 用显式几何组件替代像素/体素级自由拓扑搜索。对本项目的启发是：panel、hinge、void/notch 应作为低维显式组件，而不是让每个体素独立决定。

[23] W. Zhang, J. Chen, X. Zhu, J. Zhou, D. Xue, X. Lei, and X. Guo, “Explicit Three Dimensional Topology Optimization via Moving Morphable Void Approach,” arXiv:1704.06060, 2017.  
Link: https://arxiv.org/abs/1704.06060

> Moving Morphable Voids 用少量几何参数描述空洞边界，降低 3D 拓扑优化的设计变量和仿真自由度。对本项目的启发是：空洞不应该是随机体素噪声，而应是可解释的 hinge void / notch primitive。

[24] P. G. Constantine and Q. Wang, “Input Subspace Detection for Dimension Reduction in High Dimensional Approximation,” arXiv:1202.3508, 2012.  
Link: https://arxiv.org/abs/1202.3508

> Active subspace 思想：高维函数往往主要沿少数方向变化。对本项目的启发是：后续可从 action-response 数据中学习哪些组合变量真正影响弯折，而不是平均地搜索所有参数。

## Notes for This Project

当前 `magnetic_sheet_bandit` 更需要补强的不是单纯搜索能力，而是设计空间的物理语法。后续建议重点参考 [8]-[10] 的拓扑优化/柔顺机构思想，把自由空洞搜索改成：

```text
目标曲率分析
-> panel / hinge 功能区定义
-> MCTS-UCB 选择机制模板和区域
-> BO 优化 hinge 位置、宽度、hole ratio、磁化方向和 B magnitude
-> Voxelyze 真实验证
```

这样更容易解释：

```text
为什么弯折处出现空洞
为什么平直区保持完整
为什么某些区域磁化方向突变
为什么某个外磁场强度更合适
```
