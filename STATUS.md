# 当前状态

[总体设计](README.md) · [阶段 02 设计](docs/design/network.md) · [长期规则](AGENTS.md) · [资源配置](work/configs/resource_limits.json)

**阶段 02 首轮训练完成，待用户审核。工程 PASS，画面与灯态 FAIL。** [实测报告](reports/white/fit01.md) · 本机入口 `runs/fit01/review/index.html`。

- 保留 1280×720 原始监督。Town02 拟合组 100 段、10000 帧，三轮 7500 步。权重 `runs/fit01/epoch3.pt`，清单与曲线同目录。
- 道路和车辆位置可辨。环境模糊，前车转向灯响应缺失，逐帧重置历史的整帧误差更低。
- 下一步待审核后定位前车灯具特征损失和长序列历史影响。未开始第三阶段或独立地图验证。
