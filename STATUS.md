# 当前状态

[总体设计](README.md) · [阶段 01 设计](docs/design/pairs.md) · [长期规则](AGENTS.md) · [资源配置](work/configs/resource_limits.json)

**阶段 01 已将静态环境加入模拟 SR 与白模，完成 10 段、1000 个时刻重算。** 均为 Town02 开发数据。见[静态环境核验](reports/white/static06.md)和[标线与灯态证据](reports/white/pair05.md)。

- 本地审片入口为 `runs/pair06/index.html`。直行、转弯、近车遮挡对照为 `runs/pair06{,_turn,_occlusion}/static.mp4`。新版使用 inputs.json 和 input/static.json。旧版 pair05 仅用于对照。
- 建筑和树冠采用简化形状，围栏尚无画面覆盖。灯态 245/6000 个逐车通道未知，不能当作熄灭。静态物体仅提供几何，不含信号灯状态。
- 下一步补逐灯目标与四路来源可见性，验证缩图可读性和训练读取隔离。补围栏可见场景后核对遮挡。训练与独立验证 NOT_RUN。
