# RealityView

**[设计总目录](docs/design/README.md) · [V1.1 技术原稿 PDF](docs/design/RealityView-V1.1.pdf) · [当前网络架构](docs/design/network.md#当前网络架构) · [架构与数据流图册](docs/design/README.md#架构与数据流图册)**

[数据与白模](docs/design/pairs.md) · [训练计划](docs/design/network.md#分级训练计划) · [独立验证](docs/design/network.md#独立验证) · [实车迁移](docs/design/sim2real.md) · [当前状态](STATUS.md) · [实验报告](reports/README.md)

为座舱生成稳定、空间关系可信的第三人称跟车视频（Follow）。以《纯白模驱动的第三人称神经渲染》V1.1（2026-12-23）为最高技术依据。Tesla FSD V15 Reality View 公开画面仅作构图与体验参考，以下机位是项目约定，未取得官方标定或内部实现。

首版交付 16∶9、连续至少 10 秒的离线视频，覆盖直行、转弯、近车遮挡、切入和灯态变化。固定相机位于自车地面中心后方 8 m、上方 6 m，下俯 21°，水平视场 110°。只用于显示，生成结果不得回写 SR、感知或驾驶控制。

## 从场景快照到整帧视频

1. **同刻快照。** CARLA 模拟结构化场景信息（SR），与四路鱼眼 RGB、标定、自车位姿和自车灯态对齐。离线回放也只读当前及过去观测。
2. **纯白模几何。** 按类别放置通用网格，构建道路、标线及建筑、路灯、植被等静态环境。通过 ModernGL / EGL 离屏渲染 G-Buffer。无贴图、材质或光照，白色 RGB 只供调试。
3. **自研时序生成。** CARLA 基线从随机权重起训。网络结合白模、环视及有效历史修正投影、补出漏检车辆，统一解码整帧 RGB。直接用同帧同机位的 CARLA 原始第三人称画面监督，保留原车、光照、反射与阴影。

需保持车辆类别、位置、尺寸、朝向、轨迹、刹车和左右转向灯。具体车型、品牌、车牌和精确车色不作验收要求。道路、标线、建筑、植被、阴影、车辆接地和遮挡关系均需直接审看。工程运行、画面逼真度、空间正确性和时序连续性分别判定。

## 开发顺序和边界

按 V1.1 第 12 页，依次完成十段数据核验、小样本训练基线、独立场景对照和[实车迁移](docs/design/sim2real.md)。仿真与实车在训练、验证、部署时的画面输入始终为前后左右四路鱼眼。首轮验证网络能否利用环视修正外形、补车和还原灯态。数据按地图、路线和交互事件规划，单列同轨迹对照，分别报告场景覆盖和帧数。保留 1280×720 原始监督，参数量、数据规模与质量门槛需要实测。固定跟车机位。轻量化及端侧实时部署另行评估。仿真结论限于已验证的机位和数据条件。

## 工程目录

|要找的内容|位置|
|---|---|
|现行技术依据、分阶段设计、本机环境|[docs/design](docs/design/README.md)|
|当前进度、阻碍与下一步|[STATUS](STATUS.md)|
|分阶段实验结论、失败例、复现依据|[reports](reports/README.md)|
|主线实现|[white](white/) 下的[采集](white/capture.py)、[几何](white/geometry.py)、[生成网络](white/generator.py)和[训练](white/multi_train.py)|
|专项分析与回归检查|[实验诊断脚本](white/diagnostics/) · [自动化测试](white/tests/)|
|本地实验及审片|按报告定位 runs/ 中的实验编号。实车资料按[隐私规则](AGENTS.md#实车数据隐私)隔离。|
|技术三原则、权限与资源|[长期规则](AGENTS.md)、[唯一配置](work/configs/resource_limits.json)及[有界执行器](work/scripts/bounded_run.py)|
|旧设计与历史依据|[历史归档](docs/archive/README.md)。main 开发 V1.1，driverender_backup 保存旧路线。|
