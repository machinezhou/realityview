# RealityView

使用真实驾驶数据生成车辆后上方的虚拟第三人称 Chase View，逐步接近 Bosch Open Reality View 的视觉效果，支持后续 Follow、Orbit、Swing 视角。优先保证自车、道路、建筑和动态物体的空间与时序稳定，初期允许离线生成。

本文件是设计树的根节点，也是每次开始或恢复工作的入口。原始需求保留在 `kickoff/`，不覆盖原稿。

## 当前工作入口

- 当前阶段：**P2 / IN_PROGRESS**。
- 已完成：独立环境与 GPU 验证、单个 AV2 log、40 ticks 第三人称视频；[运行报告](reports/p0/p0_run.md)。P1 已完成 10 秒环绕/跟随及相机高度对照，工程基线已放行，画质缺陷保留；[P1 报告](reports/p1/p1_baseline.md)。
- 当前专项设计：[P2 多场景验证](docs/design/p2/README.md)。
- 当前进度与交接：[P2 STATUS](docs/design/p2/STATUS.md)。
- 已通过阶段视频：[P0 Geometry Oracle，40帧/2秒](milestones/p0/geometry-oracle-40ticks.mp4)，来源与限制见 [P0 报告](reports/p0/p0_run.md)。
- GitHub：<https://github.com/machinezhou/realityview>，本地 main 关联 origin/main，使用 SSH 同步。

## 全局约束

1. 项目固定在 `/home/lawson/projects/realityview`。文件、依赖环境、数据、权重、缓存、临时文件和产物全部放在此目录。目录外操作原则上须得到用户同意；主机只读检查涉及目录外时先确认范围。已授权的 GitHub 同步可使用现有 Git/SSH 认证，不擅自修改用户级配置。
2. 不修改 SO-101 / LeRobot 环境及其 PyTorch，不升级、卸载或复用其依赖，不擅自修改系统软件。
3. 优先项目内 `.venv`；若采用 conda，环境 prefix 和包缓存均设在项目内。安装前配置工具缓存及临时目录，检查默认行为是否仍会写入用户目录。
4. 第一轮只执行 P0，只下载一个 AV2 log。P0 通过前不安装 CARLA、不移植 DriveStudio、不训练模型、不下载全量数据。
5. 先复用开源实现与预训练权重。不使用付费 GPU/API，不要求用户提供新数据、传感器或硬件。不做 Planner、真实车辆控制、安全关键应用或实时 18 Hz 承诺。
6. kickoff 中版本、资源估计和上游能力是历史参考，执行前重新核实。不得伪造验证结果；区分已验证、理论可行和未确定。
7. 每次实验记录命令、上游 commit、本地补丁、配置、数据 ID、模型版本、许可证、耗时、峰值显存、日志及输出路径。
8. 当前阶段验收通过后再进入下一阶段。失败先定位原因，提出低成本替代方案，不无限调参。

## 总体架构

```text
V0 Geometry Oracle
AV2 RGB + 标定 + GT ego pose + LiDAR + 3D boxes
 → 因果回放 → LiDAR/单目深度融合
 → 静态 Gaussian 地图 + 动态对象记忆
 → 虚拟 Chase Camera → 天空/道路补全 + 自车模型 → MP4

V1 Camera-Only
同步 RGB + 时间戳 + 固定标定
 → 视觉运动估计 + 深度/动态对象估计 → 场景表示 → 虚拟视角

V2 受控生成增强
几何 RGB + 深度 + 置信度 + 虚拟位姿 + 历史帧
 → 低置信区域条件补全 → 保持结构的 RGB

V3 共享时空特征
图像 Backbone → Camera/Ray/Time/Relative Pose 编码
 → 跨视角与时间融合 → Shared Latents → 4DGS / MeanFlow Heads
```

V0 使用数据集几何，必须标注 Geometry Oracle，不是 Camera-Only。严格 Camera-Only 推理只允许同步 RGB、时间戳和固定标定，不得读取 LiDAR、Radar、3D boxes、GT ego pose 或未来帧；使用车速、IMU、转向则标注 Camera + Vehicle State。训练允许使用离线几何监督。

Bosch ORV 是最终视觉与架构参考；niconielsen32 的同名项目是独立显式几何基线，不能混称。ady95 教程仅作后续参考。kickoff 记载 Bosch 代码与权重尚未发布，当前发布状态需重新核实，不能声称已复现其内部模型。

## 阶段设计树

| 叶子 | 目标 | 放行条件 |
| --- | --- | --- |
| [P0](docs/design/p0/README.md) | 独立环境、单个 AV2 log、Light 40 ticks | 40 ticks 完成、MP4 可解码、第三人称可辨、证据完整 |
| [P1](docs/design/p1/README.md) | 5–10 秒视觉基线 | 静态结构稳定、动态对象无严重拖尾、有 popping 报告 |
| [P2](docs/design/p2/README.md) | 至少三种场景统一配置验证 | 可复现对照与失效分类完整 |
| [P3](docs/design/p3/README.md) | Camera-Only 评估 | 输入审计、Oracle 对照和问题定位完成 |
| [P4](docs/design/p4/README.md) | 几何与时序改进 | 单变量 A/B 证据支持结论 |
| [P5](docs/design/p5/README.md) | 受控生成补全 | 结构和时序评估支持改善 |
| [P6](docs/design/p6/README.md) | 小规模共享时空模型 | 资源可承受且有可验证收益 |

Smoke Test 只说明能运行；Geometry Demo 说明能从虚拟 Chase Camera 渲染真实道路；Visual Demo 才要求可信透视、稳定结构和动态物体。Camera-Only Demo 还需通过输入依赖审计；ORV-like Demo 是后续视觉质量目标。

首个有意义的视觉成果目标为 10 秒以上连续视频，争取 960×540 或更高，结构可辨，无大面积空洞、严重闪烁和动态对象频繁瞬移。这些是目标，不是保证。

## 工作区目录

```text
realityview/
├── README.md                 # 根节点：总体架构、约束、导航
├── .gitignore
├── kickoff/                  # 原始需求，保留不改
├── docs/design/p0…p6/        # 每个叶子包含 README.md 与 STATUS.md
├── upstream/                 # 固定 commit 的上游实现
├── .venv/                    # P0 时实际创建的独立环境
├── .cache/                   # 包与模型缓存，不提交
├── data/                     # 数据集，不提交
├── work/
│   ├── configs/              # 可复现配置
│   ├── scripts/              # 本地脚本及 wrapper
│   ├── patches/              # 上游补丁
│   └── tmp/                  # 临时文件，不提交
├── runs/                     # 运行产物，不提交
└── reports/p0…p6/            # 环境、实验、视觉、许可报告
```

目录骨架已创建，`.venv/` 在 P0 安装时创建，不能将空目录当作已建环境。Git 不保存空目录，用 .gitkeep 保留需要共享的骨架。代码、设计、配置和轻量报告同步 GitHub；原始数据、模型权重、环境、缓存、大型运行视频和上游副本不提交；经用户授权、阶段验收通过的里程碑视频可精选提交到 `milestones/`，附来源、许可和验收记录。每次提交前检查文件清单。

## 文档维护与恢复规则

每次工作先读根 README，再读当前叶子的 README.md 和 STATUS.md，最后核对引用的日志和产物。不能依赖聊天记忆推断进度。

阶段内设计变更仅修改当前叶子，并记录原因、影响和证据，不顺手修改未来叶子。根节点是稳定契约；阶段切换只更新当前入口，总体约束变动需由用户明确调整。跨阶段问题先登记在当前叶子的待决事项。

阶段状态为 NOT_STARTED / IN_PROGRESS / PASS / FAIL / BLOCKED；检查项未执行为 NOT_RUN。PASS 必须有实际证据，记录资源限制不自动算通过。每次结束工作更新完成项、证据、阻塞和下一条明确动作。设计完成与阶段运行通过分开记录。

## 评估与许可证

评估 Chase 构图、自车尺度/姿态、静态几何、动态连续性、Orbit 完整性、popping、虚构道路/车辆、耗时和显存。AV2 没有真实车外 Chase RGB GT，不能对 Chase 输出报告真实 GT PSNR。hold-out 实拍、几何伪真值和 CARLA 配对图像分别标注；PSNR/LPIPS 仅用于明确的参考图像。

代码、权重和数据许可分别核验。kickoff 记录 nicon 代码为 PolyForm Noncommercial 1.0.0，AV2 为 CC BY-NC-SA 4.0，Depth Anything V2 Small 为 Apache-2.0；实际使用前核对下载版本。P0 Light 关闭 repair，不引入 Difix。PandaSet 数据许可不能替代基线代码授权；未来商业化须重新完整审查。

## 参考与信息边界

- [Bosch ORV](https://github.com/OpenRealityView/open-reality-view)
- [P0 基线](https://github.com/niconielsen32/open-reality-view)
- [后续教程](https://github.com/ady95/open-reality-view-tutorial)
- [AV2 Sensor](https://argoverse.github.io/user-guide/datasets/sensor.html)

本次仅依据 kickoff 重建设计，外部技术状态未重新验证。DrivingForward、Instant NuRec、DriveRecon、GEN3C、FlashRender、Foundation4D 等仅保留为原稿中的后续候选，不作为 P0 依赖。
