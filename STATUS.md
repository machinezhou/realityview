# 当前状态

[总体设计](README.md) · [专项设计树](docs/design/README.md) · [第四阶段深度估计专项](docs/design/depth/README.md) · [长期规则](AGENTS.md) · [资源配置](work/configs/resource_limits.json)

## 当前阶段

**第四阶段 · CARLA 深度估计专项。** 设计已就绪，实验 NOT_RUN，等待明确启动授权。前三阶段均已完成一轮，此后按专项优化。当前优先查明远处、物体边界与周车的深度误差如何影响固定 [8 米 Follow](docs/design/follow/README.md) 的无生成投影。各因素的影响排序及可达到的精度仍未知。

## 冻结基线与限制

- **第一阶段 · 观测保留。** 已完成原始观测与来源回查。
- **第二阶段 · 时空对应。** 保持 [纯视觉无生成版](reports/phase2/night.md) 冻结。优先复核 `runs/night01/index.html` 和固定视觉位姿、只替换源距离的 `runs/depthswap/follow_8m.mp4`。Town02 直行、Town01 右转均为开发片，独立泛化验收尚未完成。
- **第三阶段 · 生成补全。** [原生整帧生成](reports/phase3/native.md)、[保真度分析](reports/phase3/fidelity.md)、[源深度对照](reports/phase3/depth_b.md)与[运动掩膜对照](reports/phase3/motion_c.md)已完成。3.1 至 3.3 及 3.4 B、C1、C2 工程 PASS，已知细节、车辆外观和局部时序仍 FAIL。四组同步审片入口为 `runs/phase3_C/index.html`，原始结果和各组对照保留。

产品验收尚未通过。第三阶段 D、E 组、生成优化、微调、实车扩展及六路和 AnyView 扩展均暂缓。保留 GCD Direct 9000 步。实车资料和派生物仅限本地受保护目录。

## 下一步

获授权后从 [4.1 误差分布](docs/design/depth/README.md#41-误差分布)开始。先核对本地工作树、未提交成果、进程、资源和冻结清单，复用两段 CARLA 现有产物。先报告误差集中位置、证据缺口和优先核查的案例。专项中的数值为建议目标，正式判据待基线核准后确定。
