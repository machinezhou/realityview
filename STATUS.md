# 当前状态

[总体设计](README.md) · [阶段 01 设计](docs/design/pairs.md) · [长期规则](AGENTS.md) · [资源配置](work/configs/resource_limits.json)

**阶段 01 已生产 10 段，工程配对通过，灯态和标线覆盖尚未验收。** 见[审查报告](reports/white/pair01.md)。Town02 共 1000 个同步时刻，均属开发集。阶段 02 训练 NOT_RUN。

- 本地审片入口为 `runs/pair03/index.html`。直行清晰版 `runs/pair03/clean.mp4`，投影叠图 `runs/pair03/pair.mp4`，其他段为 `runs/pair03_<事件>/pair.mp4`。仿真原片及回放配置在 `runs/white05/` 和 `runs/white06/`。
- ModernGL / EGL 六个附件已跑通。已按碰撞路面修正车辆接地和道路高度。只在原始画面和视频抽查范围内判断空间对应。
- 下一步先隔离灯态请求、渲染相位和曝光影响，逐车复核亮灭与可见性。补足虚线覆盖信息，检查遮挡失效和训练输入隔离。保留现有失败与未知标签，阶段核验通过后再进入训练。
