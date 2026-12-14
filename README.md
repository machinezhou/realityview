# RealityView

使用真实驾驶数据生成车辆后上方的第三人称 Chase / Follow View，逐步改善 Orbit / Swing。近期以有说服力的离线视觉 Demo 证明价值，并验证“离线 Teacher 生产监督 → 自主训练轻量模型”的演进路径。最终模型选型由实验决定，不预先承诺复现 Bosch ORV 或 Tesla 内部系统。

本文件是设计树根节点与 Codex 恢复入口。原始需求保留在 `kickoff/`。本轮是用户授权的路线调整：**Demo 优先、OmniRe/DGGT 对标、离线 Teacher、后续轻量模型**；不是新的运行验收。

## 当前状态与阅读入口

本次文档核对基线为 main `002ad6e33fe0f4812a16298019d11355fdca7754`（2026-12-14）。以下“已验证”指仓库既有报告记录，本轮没有重跑 GPU、下载数据或重新评审视频。

| 阶段 | 当前状态 | 已有证据与边界 |
| --- | --- | --- |
| P0 | PASS | 独立环境、CUDA 实算/扩展、17 passed / 2 skipped、单 AV2 log、40 ticks / 2秒可解码视频；仅 Geometry Oracle |
| P1 | PASS，限定工程基线 | 200 ticks / 10秒 tour、follow、高度对照及填洞诊断；允许已知画质缺陷进入 P2，非最终 Visual Demo |
| P2 | PASS（对照与分类） | 本地恢复六段视频及三场景证据，统一配置、完整解码、失效分类；非最终画质 |
| P3–P6 | NOT_STARTED | 保留旧专题设计；不再按原线性顺序自动执行 |
| 新 A/B 路线 | A0 IN_PROGRESS | 源码/权重预检完成；模型运行、Teacher与轻量训练仍NOT_RUN |

最新接续：P2本地证据已恢复并放行，当前进入A0-1；见[多场景报告](reports/p2/multiscene.md)与[候选预检](reports/demo_teacher/a0/preflight.md)。下方002ad6e文档核对及证据缺口描述为历史快照，已由本次本地核验补齐。

按顺序阅读：

1. 本 README → [P2 设计](docs/design/p2/README.md) → [P2 STATUS](docs/design/p2/STATUS.md)。
2. [Demo / Teacher / 轻量模型路线](docs/design/demo_teacher/README.md)及[路线状态](docs/design/demo_teacher/STATUS.md)。
3. [Codex 交接](docs/CODEX_HANDOFF.md)，核对真实本地日志、数据、磁盘与进程后再执行。
4. 历史证据：[P0 运行](reports/p0/p0_run.md)、[P0 环境](reports/p0/p0_environment.md)、[P1 基线](reports/p1/p1_baseline.md)、[P1 放行复核](reports/p1/gate_review.md)、[填洞诊断](reports/p1/ground_fill_diagnostic.md)。

历史报告中的“P1 未通过/不进入 P2”描述当时判断；最新限定放行以 P1 STATUS 与 gate_review 为准，不改写旧实验结论。P2 引用的 `reports/p2/scene_selection.json` 不在此次 main 树中，须恢复或重建证据；不能仅凭状态文字宣称文件已验证。

里程碑：[P0 40帧视频](milestones/p0/geometry-oracle-40ticks.mp4)、[P1 10秒跟随](milestones/p1/geometry-oracle-follow-10s.mp4)。二者都是 Geometry Oracle，不是纯视觉实时演示。

## 目标、优先级与非目标

近期交付三类成果：高质量第三人称连续视频；小规模跨视角模型可行性证据；按数据、算力、授权及部署需求拆解的后续投入方案。先把视觉价值和技术路线做实，再据成果讨论新增预算。未来可追加预算不等于当前已允许付费算力或大规模下载。

建议视觉目标为连续 15–30 秒、核心渲染至少 960×540，争取 1080p；先稳定 Chase / Follow，再扩展 Orbit。受单 log 时长限制时先交付可用连续片段，写明实际时长；不得拼接不同场景冒充连续轨迹。无大面积道路缺口、严重闪烁、车辆频繁瞬移及错误遮挡是验收方向，具体观察窗口和判断标准在试验前登记。这些均为目标，不是已达成指标。

不做 Planner、真实车辆控制或安全关键应用，不承诺实时 18 Hz。不要求第一版同时实现 Camera-Only、端侧部署、全部模型自主训练；也不将漂亮的离线影片当作这些能力的证明。

## 全局隔离与资源约束

1. 实验项目固定在 `/home/lawson/projects/realityview`。源码、环境、数据、权重、缓存、临时文件和产物全部在项目内；目录外操作原则上需用户同意，主机只读检查按既有授权范围执行。已授权 GitHub 同步可使用现有认证，不改用户级配置。本次可下载文档在 Codex 任务输出目录生成，不改变实验目录约束。
2. 不修改、升级、卸载或复用 SO-101 / LeRobot 依赖及 PyTorch，不改系统软件，不结束用户桌面或远程连接。
3. P0 实际使用项目内 `.conda/envs/realityview`，不是已创建的 `.venv`。保留现有基线环境；新方案若依赖冲突，另建项目内隔离环境，并计入总预算。安装前配置 conda/pip/uv/Hugging Face/Torch/XDG 缓存、编译缓存及临时目录，核对真实写入路径。
4. 当前总项目磁盘预算 **50 GB**，单次实验进程最多 **1 小时**（含该次加载、初始化、编译），P2 新增数据下载预算 **4 GB**。安装与下载另计耗时，但计入磁盘。超限停止追加工作并报告，不自动删除用户文件或反复续跑绕过时限。
5. 不使用付费 GPU/API，不购买或要求用户提供新硬件、传感器或数据，不下载全量数据集。Teacher/对标运行也受同样预算限制；完整重建若超过预算，记录受限结果，不能称为完整复现。
6. P0“首轮一个 log、通过前不装 CARLA/不移植 DriveStudio/不训练”的门槛已完成，保留其历史范围。P2 只完成已定三场景基线；OmniRe、DGGT、CARLA、训练须按新路线门槛逐项进入，不由本文直接触发安装。
7. 优先复用开源代码与预训练模型，但固定 commit、模型 revision/hash、数据 ID、配置、命令、本地补丁、许可、日志、产物、耗时和显存测量口径。无结果写 NOT_RUN，资源不足写明阻塞，不能伪造 PASS。
8. 按当前工作包门槛推进。失败先定位原因，再做有依据的低成本替代；最多两轮有依据的降配后复盘，不无限调参。任何超预算方案先列具体收益、代价和替代方案，再请求调整。

## 架构：保留基线，分离 Teacher 与推理端

```text
既有 V0 因果 Geometry Oracle ──→ P2 三场景基线 / 失效分类
                                       │
                     OmniRe / DGGT 同条件对标
                                       ↓
A：离线重建 → 动静分离 → 虚拟相机渲染 → 可选受控修复 → 视觉 Demo
                       │
                       ↓
             RGB / depth / mask / pose / provenance
                       ↓ 质量过滤、场景级划分
B：当前/历史多摄像头 RGB → 冻结 Encoder → 多视角融合 + 虚拟相机条件
                                            ↓
                                  小型回归 Decoder 起步
                                            ↓
                         需要且有证据时再引入 MeanFlow / 时序生成
```

A 允许 LiDAR、GT pose、3D boxes、未来帧和离线场景优化；输出标注 **Offline Teacher / Oracle**，声明实际输入、未来帧范围及生成修复。保留未修复输出作为几何证据。Teacher 产物是伪真值，不能因画面完整就称为真实 GT。

B 最终严格 Camera-Only 推理只允许当前/历史同步 RGB、时间戳和固定标定，不读取 LiDAR、Radar、boxes、GT ego pose 或未来帧。虚拟相机条件应由可用坐标系定义，不暗含 GT pose；车速/IMU/转向作为输入时标注 Camera + Vehicle State。训练可用离线几何监督，但输入与标签物理分离并审计读取路径。

显式几何、轻量几何辅助生成、纯生成均保留为可比较方案。Teacher 不必与推理端共享全部算法；数据生产、坐标接口、评估和核心训练过程应可掌控。先证明模型会用多视角和虚拟位姿，再扩大容量与分辨率。

## 执行路线与旧阶段映射

| 工作包 | 目标 / 进入门槛 | 完成判据 |
| --- | --- | --- |
| P2（已完成） | P1 工程基线已放行；同配置三场景 | 可复现对照、差异说明与失效分类齐全；不要求修好全部画质问题 |
| A0 技术对标（当前） | P2 证据闭合；预检可提前只读进行 | 固定 OmniRe/DGGT 版本，数据/权重/许可/资源核验，最小试验及差异报告；不可运行项明确 BLOCKED |
| A1 离线 Teacher | A0 选型有证据，预算可承受 | 新场景可重复产出目标视角与质量掩码，可靠/不可靠区域分开 |
| A2 视觉 Demo | A1 原始渲染可评估 | 连续视频、原始/修复 A/B、结构/动态/时序审查及实际成本齐全 |
| B0 配对数据 | Teacher 小样本质量通过；或明确选择可控仿真验证 | 场景级 split、坐标/时间/相机契约与过滤可复现，无训练测试泄漏 |
| B1 轻量跨视角验证 | B0 通过 | 未训练场景测试、位姿/输入消融、基线及成本报告；不以同场景拟合替代泛化 |
| B2 演进决策 | A/B 证据齐全 | 决定继续纯生成、加入轻量几何或改进 Teacher，并列新增投入能解决与不能保证解决的问题 |

A 为近期最高优先级；B 在配对小样本可用后启动，不等完整高清 Demo，也不与 A 争抢全部初期资源。上述是工作包标识，不覆盖 P0–P6 历史编号。

原 [P3](docs/design/p3/README.md) Camera-Only 改为后续专题，非离线 Demo 前置；[P4](docs/design/p4/README.md)几何/时序按 A0/A1 发现的问题调用；[P5](docs/design/p5/README.md)受控生成只在原始基线可评估后调用；[P6](docs/design/p6/README.md)小模型思想进入 B，但不强制 Shared Latents、4DGS Head 或 MeanFlow。详细门槛见[新路线](docs/design/demo_teacher/README.md)。

## 对标候选与证据边界

2026-12-14 已阅读以下上游 README / 官方介绍，仅核对公开描述，**未安装、下载权重或复现**：

| 候选 | 用途 | 必须进一步核实 |
| --- | --- | --- |
| [OmniRe / DriveStudio](https://github.com/ziyc/drivestudio) | 离线动态场景重建质量与 Teacher 候选；官方 README 包含 AV2 数据接口 | 数据预处理及辅助模型/SMPL 依赖、5070 Ti 扩展兼容、时间/显存、目标 Chase 质量；支持数据集不代表现有文件可直接运行 |
| [DGGT](https://github.com/xiaomi-research/dggt) | 前馈重建与生成修复对照、潜在 Teacher 候选 | 下载段明确 Waymo 单视角权重，但 Todo 宣称多数据集权重已发布，两者不一致；逐项检查文件与适用配置。旧 torch 安装示例不应覆盖当前环境；前馈不代表因果或实时 |
| [jack-Dong/realityview](https://github.com/jack-Dong/realityview) | 借鉴失效分类、对标和修复实验 | 作者自报结果不能转写为本项目数据，不照搬整条因果在线优化路线；其对 Tesla 内部架构的解释不是本项目已证事实 |
| [AZET RealView](https://github.com/azet-llc/realview) | 小型生成器训练方法与条件消融参考 | 单摄像头重生成和地平面 warp 不等于多视角第三人称重建；不复制其吞吐率/成本作本项目承诺 |

Bosch [ORV](https://github.com/OpenRealityView/open-reality-view)作为视觉/架构参考；[niconielsen32 基线](https://github.com/niconielsen32/open-reality-view)是独立项目，不能混称。Bosch 当前发布范围本轮未核验，不重复“尚未发布”的历史断言。其他 kickoff 候选暂不增加依赖。

## 评估与可信度

- 分开报告真实摄像头 hold-out、几何 Teacher 伪真值、仿真配对 GT；AV2 无真实车外 Chase RGB GT，不给 Chase 输出冠以“真实 GT PSNR”。
- PSNR/SSIM/LPIPS 要列参考来源、分辨率、mask 与测试 split。新视角还检查道路结构、车辆存在/位置/遮挡、自车姿态、覆盖缺口、时序、动态拖尾及失败片段。
- 光流残差不是严格 popping 事件率；天空/规则填色会影响分数。不能通过抹平细节或隐藏困难片段制造改善。
- 同场景、时间段、输出分辨率、虚拟轨迹对齐后比较；输入、未来帧、优化预算不同必须公开，并将“不同资源条件下质量探索”与公平算法比较分开。
- 播放帧率、渲染吞吐、完整进程耗时、端到端延迟分开。既有显存为每2秒采样的整卡值，含桌面且可能漏峰值，不冒充精确进程峰值。
- 自车模板、规则填洞、扩散修复等层分别记录。生成修复不得无记录地删除/新增车辆、改变道路结构；修复视频不能单独作为 Teacher 几何可信证据。

## 工作区与维护

```text
realityview/
├── README.md
├── kickoff/                    # 原始需求，只读保留
├── docs/CODEX_HANDOFF.md
├── docs/design/p0…p6/           # 历史阶段及专题
├── docs/design/demo_teacher/    # 新 A/B 路线及状态
├── upstream/                   # 固定 commit 上游副本
├── .conda/ .cache/              # 项目内环境与缓存
├── data/                       # 数据与权重，不提交
├── work/configs/ scripts/ patches/ tmp/
├── runs/                       # 原始日志/产物，不提交大型文件
├── reports/p0…p6/               # 保留原证据
└── milestones/                 # 经授权验收的精选里程碑
```

新增 reports/demo_teacher/ 仅在实际产出报告时创建；目录存在不代表工作完成。代码、配置、设计和轻量报告同步 GitHub，环境、缓存、原始数据、权重和上游副本不提交。里程碑视频附来源、许可和验收范围。

恢复工作先读取文档，再核对本地事实。阶段状态使用 NOT_STARTED / IN_PROGRESS / PASS / FAIL / BLOCKED；检查未执行为 NOT_RUN。每次收尾记录完成项、证据路径、未解决问题、资源余额和下一条动作。历史阶段保持原证据；本轮经用户明确授权才调整根架构与后续专题入口。后续常规修改限当前工作包，跨阶段变动须有清晰决策记录。

## 数据、权重和许可

沿用 P0 归档的版本许可记录：nicon 基线 PolyForm Noncommercial 1.0.0、AV2 CC BY-NC-SA 4.0、Depth Anything V2 Small Apache-2.0；新增版本及用途另核验。代码、权重、数据、人体模型和派生产物分别登记，不能用一个组件许可证替代全链路审查。

许可与真实数据获取是后续预算可投入解决的事项，不作为现在要求全部自研或采集的理由；但仍须遵守当前使用范围。DGGT README 自述 Apache-2.0 并提示部分 VGGT 派生文件受上游许可，不能据 README 宣称全依赖均同一许可。展示、发布、训练和商业化范围在实际使用前分别确认。

本次引用会话中部分助手消息仅返回内容占位符，未恢复其正文；方向依据用户本次明确确认及可读取讨论，具体门槛是本轮执行设计建议。没有将缺失聊天内容、论文展示或上游自报成绩写成本项目运行结果。
