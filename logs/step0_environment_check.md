# Step 0 环境记录

当前新项目复用原论文代码环境：

```bash
conda activate magsoft
```

原项目路径：

```text
/home/mesonluuuu/lab/data_driven_magnetic_soft_material_design-main
```

原项目可执行 Voxelyze 已复制到：

```text
/home/mesonluuuu/lab/magnetic_sheet_bandit/bin/voxelyze
```

原项目里最相关的逻辑位置：

```text
tools/read_write_voxelyze.py  # 写 .vxa、读 Voxelyze 输出
tools/evaluation.py           # 调用 Voxelyze、计算 fitness
src/base.py                   # Sim / Env / Objective / BC 基础类
run.py                        # 原项目主入口
```

本项目当前先使用 `mock` backend 跑通优化闭环。真实 Voxelyze backend 的下一步是从
`tools/read_write_voxelyze.py` 中抽出最小 `.vxa` 写入逻辑。

