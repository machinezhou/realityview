> ARCHIVED — 历史证据，禁止作为当前执行指令。现行入口：[总体设计](../../../../../../README.md)。

# P6：共享时空模型

> 2026-12-14 调度更新：本页保留为原专题设计。由 B0 配对数据质量通过触发小规模 B1 实验，不再必须等待 P5 PASS。先用简单回归验证多视角与位姿条件，Shared Latents、4DGS/MeanFlow heads 均为待验证选择。执行顺序以[新路线](../demo_teacher/README.md)为准，下方旧“阶段入口”中的线性前置关系已被替代。状态仍 NOT_STARTED，实验 NOT_RUN。

上级契约：[根 README](../../../../../../README.md)。状态：[STATUS.md](STATUS.md)。

## 阶段入口

P5 PASS 且生成增强已有证据支持。当前为后续阶段边界设计，不是立即执行任务。进入阶段后仅在本叶子补齐实际版本、数据、命令、配置、指标定义和资源预算。

## 专项设计

冻结图像 Backbone 并缓存特征，引入 Camera/Ray/Time/Relative Pose 编码，以小型跨视角与时间模块、短窗口生成 Shared Latents，连接 4DGS / MeanFlow heads。先定义数据契约、显存预算和最小实验。

## 验收

与既有基线比较画质、结构、动态连续、时序、耗时和显存，提供共享特征收益的可复现证据。

报告放在 reports/p6/，产物放在 runs/，精确路径登记本叶子 STATUS.md。遵循根节点实验记录和许可证规范。

## 范围限制

不在单张 5070 Ti 上从零训练大型 Foundation Model，不做 Planner，不声称复刻 Bosch 未公开内部模型。
