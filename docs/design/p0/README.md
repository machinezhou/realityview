# P0：环境与短视频验证

上级契约：[根 README](../../../README.md)。执行状态：[STATUS.md](STATUS.md)。当前仅实施本阶段。

## 目标与输入

在 RTX 5070 Ti 上验证独立环境和显式几何基线，以单个 AV2 log 生成 40 ticks 第三人称 MP4。不承诺 Bosch 级质量。

- 上游：niconielsen32/open-reality-view，实际执行时固定 commit。
- 唯一 log：`d5fa4d54-74ba-369c-a758-636441ad7f07`。
- 输入：7 路 ring RGB、标定、GT ego pose、LiDAR、3D boxes，标注 Geometry Oracle。
- 历史环境参考：Python 3.12、torch 2.11.0 / torchvision 0.26.0 cu130。只在独立环境验证可用性和兼容性，不照搬 SO-101 环境。
- 配置起点：上游 configs/reality_view_av2_light.yaml，复制至 work/configs/av2_light_5070ti.yaml，设置 max_ticks: 40，关闭 repair。

## 执行顺序

1. 隔离检查：所有写入保持在项目内。配置 pip/uv/Hugging Face/Torch/XDG 缓存和临时目录，保存实际变量。主机检查涉及目录外只读信息时先确认范围，不能修改系统或用户配置。
2. 主机检测：记录 OS、Python、GPU、驱动、空闲/总显存、内存、磁盘、nvcc、ffmpeg 与 H.264 编码器。预期 Blackwell sm_120 需实际检测。PyTorch CUDA runtime 与系统 Toolkit 分别记录。缺失工具如实记录。
3. 核对上游：克隆到 upstream/，记录 commit 和工作树状态。读取实际 README、依赖、架构、下载脚本、Light 配置及运行参数；核实许可证和写入路径。默认下载到项目外时用本地配置或 wrapper 修正，不直接照抄旧命令。
4. 创建项目内独立环境并安装核实后的依赖。检查 torch/torchvision、CUDA build、capability 和 arch list；实际运行 CUDA 矩阵乘法并同步，不能只检查 is_available。运行上游 pytest，保存失败/跳过原因。确需编译扩展时才评估 Toolkit。
5. 只下载指定 log 至 data/av2/，记录来源、实际大小、结构、时间戳及相机/标定/pose/LiDAR/boxes 完整性。约 0.8 GB 是原稿估计，以实测为准。
6. 建立本地配置副本，确认实际配置语义、40 ticks、输入输出路径，保存相对上游差异。不得直接覆盖上游配置。
7. 根据实际 CLI 调用 scripts/run_live.py，使用本地配置、实际 log 路径及 --headless --tour --name p0_av2_light_5070ti；首次不加 --save_world。先确保产物写入项目内，并采集显存峰值和总耗时。
8. 检查完成 ticks、MP4 解码、帧数、时长、分辨率；生成关键帧联系表，检查第三人称构图和可见缺陷。退出码为零不等于视觉通过。

文件名和参数来自 kickoff，执行前以固定 commit 的实际实现为准。上游变化先记入本叶子，再适配。本设计不代表这些步骤已经执行。

## 失败与资源处理

OOM 先定位阶段。可降至 10 ticks 验证功能，再一次只修改一个参数：渲染大小、采样、场景范围或 Gaussian 上限。理解 RV_GPU_MEM_FRAC 的行为后才使用。CPU fallback 仅说明功能可运行。

两轮有依据的降配仍失败则停止，记录日志、根因判断与低成本替代方案。只跑 10 ticks 或仅记录资源限制不能放行 P1。

## 证据和验收

报告放在 reports/p0/，实际路径登记 STATUS.md：

- host_environment.md：主机检查命令和输出。
- p0_environment.md：隔离路径、版本、CUDA 实算、测试结果和许可。
- p0_run.md：完整命令、commit、补丁、配置、数据/模型 ID、起止时间、耗时、峰值显存及测量方法、错误与输出路径。
- p0_visual_review.md：解码结果、关键帧联系表、视角判断和质量缺陷。
- blockers.md：有阻塞时记录，不预填成功结论。
- runs/ 下 MP4、metrics、配置与完整日志。上游未生成某项时注明并补测，不伪造原生指标。

PASS 须同时满足：至少完成 40 ticks；MP4 可解码；虚拟第三人称视角可辨；环境隔离和运行证据完整；影响验收的错误已解决。粗糙画质可接受为 P0，但不代表 P1。否则标记 FAIL 或 BLOCKED 并解释。

## 已确认的资源与实施决策（2026-12-12）

- 用户接受 Geometry Oracle 作为阶段成果，但后续必须具备转向 Camera-Only 的条件。P0 不实现纯图像模型，也不能把接口可替换等同于纯图像画质已达标。
- 首轮项目磁盘预算为 50 GB，覆盖环境、包缓存、编译工具链、数据、模型、临时文件与产物。安装前估算下载和解包峰值；达到预算前停止追加下载并报告，不自动清理用户文件。
- 单次实验最多 1 小时，包含初始化、编译和模型加载等本次进程内工作；达到上限时先保存可用日志和指标，再有序停止，标记未完成。安装和下载单独计时记录，不混入渲染性能。
- 用户确认不会同时运行其他 GPU 重负载。保留桌面和远程连接，不结束用户程序；每次启动前测量实际空闲显存。
- 主机目录外只读检测已获本次授权。系统/其他项目仍不得修改。
- 基于当前系统 Python 缺少 ensurepip、已有 conda，优先评估项目内 `.conda/envs/realityview`；包缓存与工具缓存均设在本项目内，不改 conda base 或用户级配置。根节点原有 conda 选项允许此方案。
- ffmpeg/ffprobe、ninja 和确需的 CUDA 编译工具仅在项目内安装。先验证 CUDA 矩阵计算、扩展编译、短片编码和解码，再运行完整流水线。

## 转向 Camera-Only 的准备要求

P0 结束时除视频验收外，须交付以下交接证据：

1. 输入依赖表：列出 RGB、时间戳、标定、LiDAR、boxes、GT ego pose 各自的读取位置、用途和可替代模块，明确在线输入与离线评估数据的边界。
2. 接口记录：记录相机命名、坐标系、单位、时间同步、标定方向、ego motion 及动态对象的数据形状。优先复用上游接口，用配置或 wrapper 隔离，不为未来阶段提前搭建大型框架。
3. 可复现基线：保存固定 commit、配置、场景时间段和虚拟相机轨迹，支持后续同条件对照。先审计日志和配置是否足以重现，不开启大型 save_world。
4. 替换清单：分别规划视觉深度、视觉运动估计、检测跟踪如何替代三类 Oracle 信息；对未验证项写明风险，不承诺它们即插即用。
5. 推理审计方案：后续纯图像推理应能在禁用 LiDAR/boxes/GT pose 读取的条件下运行；仅配置名称含 camera 不算通过审计。

上述是 P0 的交接准备，不改变 P1/P2 的视觉与多场景验证顺序，也不提前执行 P3。后续阶段开始前检查这些证据，并在对应叶子细化实现。

## 后续设计待处理事项

P3 的通过应定义为评估完整、输入审计完成且问题定位清楚，不要求效果已满意；否则 P4 无法接收有待改进的结论。本项在进入 P3 时修改其叶子，当前不改未来阶段设计。

当前源码审计与转向接口记录见 [Camera-Only 交接](camera_only_handoff.md)。
