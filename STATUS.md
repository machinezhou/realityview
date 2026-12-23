# 当前状态

[总体设计](README.md) · [阶段 02 设计](docs/design/network.md) · [长期规则](AGENTS.md) · [资源配置](work/configs/resource_limits.json)

**阶段 02 首轮训练完成，待用户审核。工程 PASS，画面与灯态 FAIL。** [实测报告](reports/white/fit01.md) · 本机入口 `runs/fit01/review/index.html`。

- 保留 1280×720 原始监督。Town02 拟合组 100 段、10000 帧，三轮 7500 步。权重 `runs/fit01/epoch3.pt`，清单与曲线同目录。
- 道路和车辆位置可辨。环境模糊，前车转向灯响应缺失，逐帧重置历史的整帧误差更低。
- 首批只有两条自车路线。已更新[场景覆盖计划](docs/design/pairs.md#场景覆盖计划)，新数据未采集。
- 模糊根因未定位。下一步按[对照顺序](docs/design/network.md#阶段-02-对照顺序)在固定样本上核查源视角、投影和局部细节传递，分开评估数据多样性。尚未进入第三阶段。
