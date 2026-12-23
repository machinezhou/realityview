# 当前状态

[总体设计](README.md) · [阶段 02 设计](docs/design/network.md) · [长期规则](AGENTS.md) · [资源配置](work/configs/resource_limits.json)

**阶段 02 细节传递对照完成，待审核。画质与灯态未通过。** [控制变量报告](reports/white/detail01.md) · [首轮结果](reports/white/fit01.md) · 本机审片 `runs/detail_review02/index.html`。

- 保留原 1280×720 监督及首轮权重。六组续训未恢复清晰度。仅监督对齐边缘能恢复部分纹理，但出现错贴、网格纹，整帧误差升高。诊断分支未替换原模型。
- 下一步待审核。建议保留全图损失，检验能否仅靠推理输入辨别可靠纹理。原网络的实际选点与投影对齐需分开评估。
- [场景覆盖计划](docs/design/pairs.md#场景覆盖计划)尚未执行。未进入第三阶段。
