# 当前状态

[项目首页](README.md) · [设计总目录](docs/design/README.md) · [实验报告](reports/README.md) · [长期规则](AGENTS.md)

**阶段 2.4 四万帧已封存，M 有界训练任务已启动。** [全量核验](reports/white/resume24.md#全量封存)通过，400 段训练、320 个路线组，复用原 Town05 验证集，Town10HD 仍封存。

- **仿真**　按[四万帧配方](docs/design/network.md#四万帧扩量)从随机权重训练和选优。运行入口 runs/m24train01/，采集移交与训练结果由 runs/s24watch01/、runs/s24queue03/ 记录。启动时对全量缓存、原始输入和监督做摘要复核。完成后核验最佳、末轮回放，比较旧训练片和验证片，新增片单列。
- **实景**　已按[共同要求](docs/design/sim2real.md#与-carla-共用输入要求)核查全部训练、验证与四段实景输入。[两段露天道路](reports/white/resume24.md#实景可供输入与缺口)已完成 road07 万帧 M 回放。补充部分建筑、灯杆、树木和标线，不能确认类别的竖向体块保留遮挡并置未知。真实动态、有效视野、同步及静态地图仍有缺口。[车库入口](reports/white/resume24.md#parkocc-室外转入车库)和 [AVM-SLAM 地库](reports/white/resume24.md#avm-slam-地库)只作补充。最终选优后各组按相同输入与历史条件比较两版 M。
- **后续**　独立验收仿真、冻结实景及仿真缺项对照。仅对用户追加的 ParkOcc 19 两张预览执行冻结 Difix，保留未修复版本。实景训练、修复器训练或接入主线另行决策。
