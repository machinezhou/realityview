# 当前状态

[总体设计](README.md) · [专项设计树](docs/design/README.md) · [第四阶段深度估计专项](docs/design/depth/README.md) · [长期规则](AGENTS.md) · [资源配置](work/configs/resource_limits.json)

## 当前阶段

**第四阶段 · CARLA 深度估计专项。** 4.1 至 4.4 已完成两条开发片的基线核准、影响排序、观测分析和控制变量对照。[4.5 正式方案](docs/design/depth/README.md#45-针对性优化)只采用第一项长短间隔选择和第二项上方局部校正。正式组合为 `mixlocal`，使用[独立入口](work/scripts/follow8/run.sh)。[复核说明](reports/phase4/follow8.md)列出使用方式、证据与限制。第三项局部表面改距、第四项历史来源重选均保持原流程。近地约束不变。

## 冻结基线与限制

- **第一阶段 · 观测保留。** 已完成原始观测与来源回查。
- **第二阶段 · 时空对应。** 保持 [纯视觉无生成版](reports/phase2/night.md) 冻结。优先复核 `runs/night01/index.html` 和固定视觉位姿、只替换源距离的 `runs/depthswap/follow_8m.mp4`。Town02 直行、Town01 右转均为开发片，独立泛化验收尚未完成。
- **第三阶段 · 生成补全。** [原生整帧生成](reports/phase3/native.md)、[保真度分析](reports/phase3/fidelity.md)、[源深度对照](reports/phase3/depth_b.md)与[运动掩膜对照](reports/phase3/motion_c.md)已完成。3.1 至 3.3 及 3.4 B、C1、C2 工程 PASS，已知细节、车辆外观和局部时序仍 FAIL。四组同步审片入口为 `runs/phase3_C/index.html`，原始结果和各组对照保留。
- **第四阶段 · 8 米 Follow。** 保留原始 A，后续对照以 `mixlocal` 为起点。开发片空间通过率 51.50%，严格通过率 32.55%。原基线、第三第四项试验及后续判断复核产物独立保留。原始对照入口为 `runs/phase4_1/index.html`，前两项对照为 `runs/phase4_5b/compare.html`。正式输出在 `runs/follow8_approved_{straight,turn}/follow_8m.mp4`。两条路线共 202 帧工程一致性复核 PASS。空间质量 FAIL，独立场景 NOT_RUN。

产品验收尚未通过。第三阶段 D、E 组、生成优化、微调、实车扩展及六路和 AnyView 扩展均暂缓。保留 GCD Direct 9000 步。实车资料和派生物仅限本地受保护目录。

## 当前判断与下一步

草坡已有观测的严重偏近、水面观测不足、近地高度假设和外车缺口仍未解决。已确认不同时间使用同一类测距复核，结论可能受共同偏差影响。第三、第四项先评审新设计，等待确认后再实施和实验。独立场景验收尚未启动。
