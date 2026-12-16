# RealityView

当前决策（2026-12-16）：**预训练模型优先，冻结从零CNN。** 使用现有GCD Direct及CARLA配对数据，先单路零样本基线，再在可行时参数高效微调及对照，之后评估六路适配。离线实验允许完整视频窗口，Follow GT只用于监督/评估，不进入推理；实时因果约束延后。见[G3专项设计](docs/design/generation_first/G3_PRETRAINED.md)。已有实验和失败证据全部保留，不重复采集，不恢复G2.1历史约束优化。

本轮已完成零样本基线、60步单路LoRA与受控对照：工程可行，独立测试MAE仅改善0.64%，时序未改善，画质未达标。见[实际审查](reports/g3_gcd_pretrained/review.md)。

目标：从车载摄像头视频生成车辆后上方的第三人称 Follow / Chase 视频。**默认端到端学习，先用预训练模型验证最终效果；只有实验说明必要时才引入显式几何。** 三维重建是可选手段，不是项目目标。

## 当前入口

2026-12-14按用户提供的完整讨论切换主线。旧主线及未提交的OmniRe准备已完整保存到远端 `backup`（`6f97c67`），main保留Git历史，通过普通提交演进，不强制推送。历史报告、数据和环境不删除。

- 当前：[Generation-first设计](docs/design/generation_first/README.md) → [状态](docs/design/generation_first/STATUS.md)。
- 执行指令：[AGENTS.md](AGENTS.md)；交接：[docs/CODEX_HANDOFF.md](docs/CODEX_HANDOFF.md)。
- 已完成G1：官方样本与AV2 RGB零样本均生成14帧，每段完整运行约20.4秒。见[首次审查](reports/gcd/review.md)和[工程里程碑视频](milestones/g1/README.md)。
- G2已跑通固定Follow及64帧/6.4秒连续窗口，见[视频](milestones/g2/README.md)和[审查](reports/gcd_direct/review.md)。[G2.1历史约束](reports/gcd_history/review.md)未解决身份漂移，已停止GCD优化；[G3可行性](reports/g3_carla/feasibility.md)已评估，现按用户授权进入G3：300GB预算、六路同步环视输入和Follow真值，320组冒烟验证。
- 暂停：Geometry Oracle优化、OmniRe/DGGT、显式深度/点云/动态分离、重建Teacher及Student蒸馏。它们不再是主线前置。
- 当前未证明：真实场景忠实度、长视频、高清、实时性、自由Orbit；不能把论文展示当成本项目结果。

## 实验顺序

| 工作包 | 目标 | 放行证据 |
| --- | --- | --- |
| G0 | 备份与路线切换 | backup远端验证、主线文档与隔离约束 |
| G1 | GCD预训练模型最小推理 | 固定源码/权重、14帧视频、实际资源与失败记录 |
| G2 | 固定Follow效果评估 | 输入/输出并排检查道路、车辆、运动、幻觉；官方样本与真实域分开 |
| G3 | CARLA最小配对学习 | 仅在G1/G2结论支持且资源可行后启动 |
| G4 | 多摄像头与时序融合 | 以对照证明增加观测的收益 |
| G5 | 轻量模型/非扩散/部署 | 以实际质量和延迟决定，不预设架构 |
| G6 | 真实域迁移 | 后续按失败证据推进 |

GCD是能力探针，不预先定为最终架构。14帧/低分辨率试验不等于15–30秒、960×540目标达标；生成逼真也不等于未观测区域真实。G2.1历史约束优化冻结；G3已授权复用GCD预训练权重及小规模配对微调，不下载完整训练集。

## 资源和隔离

1. 全部实验文件、环境、模型、缓存、临时文件留在 `/home/lawson/projects/realityview`。不改系统、不改或复用SO-101/LeRobot环境。
2. 保留P0环境 `.conda/envs/realityview`；GCD使用独立项目环境。安装前设置项目内所有缓存，记录依赖和适配，不照抄不兼容的旧CUDA栈。
3. 总项目上限 **300,000,000,000字节**；单次模型实验最多 **3600秒**，包括加载/初始化/编译。安装与下载单独记录耗时，但同样计入磁盘。不得自动清理用户数据或反复重启绕过限制。
4. 首轮使用 `pardom_gradual_rgb.ckpt`；用户要求继续并加长后，追加官方 `pardom_direct_rgb.ckpt` 验证固定目标，保留原模型；下载前核对真实长度、可用空间和临时峰值。不购买算力/API，不新增硬件，不下载全量数据。
5. 最多两轮有依据的降配后复盘；缺包/接口兼容修复与模型效果调整分别记录。不为架构完整性增加模块。
6. 固定源码commit、模型URL/长度/hash、输入帧/时间戳、配置、随机种子、补丁、许可证、耗时、显存及日志。无运行结果明确写NOT_RUN。
7. GitHub同步已授权；只提交代码、设计和轻量证据。经阶段验收的精选视频可上传，附来源与限制。权重、数据、环境、缓存不提交；不强推，不覆盖未提交成果。

## 冻结成果

旧Geometry Oracle P0/P1/P2分别完成运行链路、工程基线、多场景对照；不代表端到端或最终画质通过。记录继续保留：[P0](reports/p0/p0_run.md)、[P1](reports/p1/gate_review.md)、[P2](reports/p2/multiscene.md)、[旧Teacher预检](reports/demo_teacher/a0/preflight.md)。旧P3–P6及Demo/Teacher的下一步描述均为冻结历史，不能自动触发执行。

既有里程碑：[P0](milestones/p0/README.md)、[P1](milestones/p1/README.md)、[P2](milestones/p2/README.md)。它们使用AV2额外几何输入，不能混称GCD或Camera-only成果。

GCD官方实现：https://github.com/basilevh/gcd 。代码、权重、依赖和样本许可分别核对；保留上游声明，不把代码许可替代权重许可。

模型语义核对：本次指定的pardom_gradual_rgb训练配置为move_time=13、interpol_sine、camera_control=none，14帧逐步转换到固定的后上方目标（位置[-8,0,8]，朝向[5.60,0,1.55]）。固定的是预设目标与轨迹，不是全片相机偏移恒定。全程固定目标视角对应上游direct模型（move_time=0），首轮未下载，后续G2为固定Follow追加验证。G1仅验证指定gradual模型的生成链路，不冒充全程固定Follow验收。

2026-12-16执行结论：原生离线零样本基线、单路60步LoRA及效果对照已完成。工程PASS，独立测试MAE仅改善0.64%、时序未改善，画质未达标；六路适配已评估但未实施。结果见 `reports/g3_gcd_pretrained/review.md`。不重复运行已完成任务。
