# RealityView：总体设计

从六路同步环视RGB视频生成车辆后上方的第三人称Follow / Chase视频。参考Open Reality View的视觉目标，优先复用公开预训练模型及其原生学习机制，在本机先完成可评审的离线结果；不要求复刻未公开的内部网络。

## 目标与边界

核心是稳定、忠实的第三人称场景：自车持续可见、形态可辨、位置和尺度可靠，道路、建筑与标线连贯，周围交通参与者不频繁消失、瞬移或产生拖影。视觉结构和时序质量优先于实时速度。长期演示方向是10秒以上连续视频、960×540级或更高分辨率，以及有依据时的Orbit等相机控制；它们不是当前已经具备的能力。

当前采用生成优先的端到端路线：继承预训练模型已有视觉能力，通过配对学习适配所需视角与多摄像头观测。多路输入的价值取决于能否利用额外观测还原车辆并维持时序稳定。单路画质不作为六路接入的前置门槛。当前不从零设计生成骨干，不引入显式几何重建或Teacher，也不以历史失败的采样约束代替训练适配。

离线实验允许模型使用完整输入视频窗口；实时因果约束后置。推理只使用输入摄像头提供的画面，可配合模型所需的相机参数与位姿。Follow 目标画面仅用于监督与评估。CARLA配对真值来自模拟器，不代表真实域泛化；真实驾驶数据没有Follow GT时，不报告虚构的配对指标。

## 设计树与文档职责

```text
README.md                         总体目标、边界和架构
├── AGENTS.md                      长期执行与文档维护规则
├── STATUS.md                      唯一当前状态、阻碍和下一步
├── work/configs/resource_limits.json  唯一资源限制来源
└── docs/design/README.md           专项设计索引
    └── generation_first/README.md  生成路线的接口与评价原则
        ├── g3/README.md            G3 六路基线
        └── anyview/README.md       独立候选验证
```

- [专项设计索引](docs/design/README.md) → [生成路线](docs/design/generation_first/README.md) → [G3专项](docs/design/generation_first/g3/README.md) · [AnyView](docs/design/generation_first/anyview/README.md)
- [当前状态](STATUS.md)与[长期执行规则](AGENTS.md)
- [资源配置](work/configs/resource_limits.json)
- [历史归档](docs/archive/README.md)：冻结设计与原始Kickoff，不参与当前调度。

实验报告、失败证据和精选视频分别保存在`reports/`、`runs/`和`milestones/`，用于验证结论，不用于隐式下达下一步指令。项目不涉及驾驶决策或真实车辆控制。
