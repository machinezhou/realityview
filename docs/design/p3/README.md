# P3：Camera-Only 评估

上级契约：[根 README](../../../README.md)。状态：[STATUS.md](STATUS.md)。

## 阶段入口

P2 PASS。当前为后续阶段边界设计，不是立即执行任务。进入阶段后仅在本叶子补齐实际版本、数据、命令、配置、指标定义和资源预算。

## 专项设计

阅读上游 docs/tesla.md、configs/tesla_world_v12b.yaml 与 loader，核实 Tesla 数据可用性、布局和许可。评估标定/鱼眼、同步、视觉 ego motion、深度尺度与时间一致性、检测跟踪。与 AV2 Geometry Oracle 并排比较，注明数据差异的影响。

## 验收

输入依赖审计、运行结论、对照证据、资源记录和问题清单完整。推理不得读取 LiDAR/Radar/boxes/GT ego pose/未来帧；训练监督与推理输入分离。

报告放在 reports/p3/，产物放在 runs/，精确路径登记本叶子 STATUS.md。遵循根节点实验记录和许可证规范。

## 范围限制

使用车辆遥测则标注 Camera + Vehicle State，不能称严格 Camera-Only。
