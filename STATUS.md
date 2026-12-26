# 当前状态

[项目首页](README.md) · [设计总目录](docs/design/README.md) · [实验报告](reports/README.md) · [长期规则](AGENTS.md)

**阶段 2.4 四万帧已封存，M 有界训练任务已启动。** [全量核验](reports/white/resume24.md#全量封存)通过，400 段训练、320 个路线组，复用原 Town05 验证集，Town10HD 仍封存。

- **仿真**　按[四万帧配方](docs/design/network.md#四万帧扩量)从随机权重训练和选优。运行入口 runs/m24train01/，采集移交与训练结果由 runs/s24watch01/、runs/s24queue03/ 记录。启动时对全量缓存、原始输入和监督做摘要复核。完成后核验最佳、末轮回放，比较旧训练片和验证片，新增片单列。
- **实景**　[ParkOcc 两段露天道路](reports/white/resume24.md#露天场景的深度与遮挡)已按历史点云重建路面和路侧，排除重复扫描，封存 road03 并完成万帧 M 冻结回放。行人漏失和周车变形仍明显。旧矩形地面输入退出对照。[车库入口](reports/white/resume24.md#parkocc-室外转入车库)和 [AVM-SLAM 地库](reports/white/resume24.md#avm-slam-地库)保留作补充。四万帧最终选优后按[同一输入与历史](docs/design/sim2real.md)完成四段对照。地库只验证剖面，近地弱参照不能代表全场景。
- **后续**　工程、空间、清晰度和时序分别判定。Difix、Fixer 保留原始权重。临时 Difix 预览已按要求停止，不自动续跑。实景适配训练和修复验证另行决策。
