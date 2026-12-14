# A0 固定版本与源码预检（2026-12-14）

结论：P2 已闭合，可进入候选适配。OmniRe保留为优先离线质量候选；DGGT保留为前馈对照，不能照README直接运行。**本报告完成只读预检，不是完整A0对标PASS；模型/GPU运行仍NOT_RUN。** 未安装候选依赖或下载权重，不改既有P0环境。

## 来源与检查方法

- DriveStudio / OmniRe：[e59bda4fa681f829dbb1d65f0de582b0f633c450](https://github.com/ziyc/drivestudio/tree/e59bda4fa681f829dbb1d65f0de582b0f633c450)。
- DGGT：[a3276d2bbe4cbb03bcc117830b1836110a27adeb](https://github.com/xiaomi-research/dggt/tree/a3276d2bbe4cbb03bcc117830b1836110a27adeb)。
- 已读文件、永久链接及本地文本快照hash：[source_manifest.json](source_manifest.json)。快照在upstream/a0-source-audit/，仅为部分源码审计副本，非完整可运行checkout，不提交上游全文。
- 使用work/scripts/audit_a0_sources.py做AST参数审计及本地argparse最小验证，没有执行第三方模型代码。
- [DGGT模型库元数据](dggt_weight_metadata.json)及[HTTP HEAD检查](weight_head_checks.json)单独存档；元数据存在和HTTP200不等于权重已下载/校验/加载成功。

## OmniRe：需要完成的适配

| 核对项 | 已确认 | 执行影响 |
| --- | --- | --- |
| 主仓库许可 | 固定版本LICENSE为MIT | 第三方库、SMPL、辅助权重和数据仍须分别记录 |
| 依赖 | requirements固定torch2.0/cu117、xformers0.0.18、numpy1.23.1等 | 不覆盖现有torch2.11/cu130；需项目内独立环境与现代CUDA扩展兼容验证，尚未试装 |
| AV2预处理 | 官方文档要求转换images/lidar/calib/pose/masks/objects；源码读取argoverse_train_list.txt | 当前3个val log不能靠改目录名当train列表；需明确自定义场景映射及转换契约 |
| 天空mask | AV2文档标为required，示例为旧SegFormer/mmcv环境 | 先评估现代兼容提取器及输出等价性，不照抄旧CUDA栈 |
| 人体 | 7cams默认load_smpl:true，omnire.yaml含SMPLNodes | SMPL文件及姿态链路未准备；若关闭须另列为简化模型，不能声称完整OmniRe复现 |
| 优化 | 默认30000步，背景初始化80万LiDAR点+20万随机点 | 1小时内是否完成未知；首次限制窗口/点数/迭代并明确smoke性质 |
| 新视角 | 默认front_center_interp | 不是现成Chase；需核对相机坐标、米制尺度、自车姿态及输出接口 |

这些是源码与文档核对，不是实测兼容失败；不能据此断言5070 Ti跑不了。现有P0环境通过也不能证明这些扩展通过。

## DGGT：权重与源码边界

模型库revision为735ac9a6486057b1eb886c33a8c6dc79e0b43214。已列出Waymo、AV2、nuScenes权重，纠正上一轮仅凭README留下的“是否齐备未知”。AV2权重HTTP HEAD返回200、长度5,411,266,402字节；SegFormer B5返回200、长度1,016,455,151字节。文件内容尚未下载，LFS hash仅为远端元数据声明。模型卡license为cc-by-nc-4.0，不能用代码README的Apache-2.0代替权重条款；NOTICE还提示VGGT派生内容许可。

| 检查 | 源码证据 | 结论与最小处理 |
| --- | --- | --- |
| 命令行不一致 | inference.py定义-diffusion，约300行使用args.difix | AST发现唯一未声明属性difix，本地argparse复现AttributeError；适配层统一命名，不改写为“模型已运行报错” |
| 非纯RGB运行入口 | mode2强制读取sky mask、dynamic_mask、gt_depth；dataset动态mask可缺省，depth缺失用零张量 | 区分网络images输入与脚本评估/合成依赖；禁止用零depth算有效深度成绩。原始模型smoke应剥离可选评估，不伪造GT |
| 可选模块耦合 | 文件顶层导入Difix与TAPIP3D；mode3及修复仍含path_to_*占位符 | 原始前馈smoke需延迟导入，mode2不下载修复/跟踪权重；插值/修复单独验收 |
| 时间窗口 | dataset mode2固定start_idx=0，时间戳按索引构造 | CLI start_idx不能直接认作实际窗口生效；新适配器必须记录真实时间戳及采样映射 |
| 相机数量 | loader显式处理1或3views | 不宣称已支持当前7路AV2组合；先单路功能检查，再多路适配 |
| 虚拟视角 | mode2以预测的原相机extrinsic/intrinsic光栅化 | 原视角重建不是Chase；需新增可审计目标位姿和尺度对齐，不能直接当公平第三人称对比 |

[静态检查结果](dggt_static_checks.json)。这些问题不证明网络能力不成立，但说明“下载模型→直接第三人称Demo”缺少工程环节。网络定义的forward(images)不等于整个官方脚本已通过严格Camera-Only审计。

## 资源与最小执行工作包

恢复时项目约15GiB（50GB预算内），GPU总16303MiB、桌面等已用约1280MiB；此空闲量只是当时快照。候选新增环境、包缓存、编译和中间数据峰值尚未测得，不能把权重文件大小当完整内存预算。

DGGT只下载AV2权重+SegFormer约6.428GB；若再加Difix会再增加5.203GB，不计跟踪器及环境。首轮不下载全套。独立环境若重复Torch/CUDA，安装峰值须另算；没有确认完整增量前不启动下载。OmniRe主模型按场景优化，不需要把DGGT训练权重作为前置；辅助模型/SMPL的下载量仍待决。

下一工作包为 **A0-1：OmniRe最小隔离环境与AV2转换适配**：

1. 固定源码checkout，读第三方许可证与实际import依赖，列最小包清单、下载/解包/编译峰值；总预算保持50GB。保持P0环境不变。
2. 从原log前2秒生成小规模可追溯转换清单（相机ID、源时间戳、坐标变换、LiDAR、boxes），核对官方loader和现有AV2 API差异。先只做小窗口，不复制全部数据。
3. 用项目内独立环境验证CUDA矩阵与最小Gaussian前向/反向，再尝试背景+刚体的简化重建。明确“不含SMPL完整OmniRe”，人体/非刚体不能当通过；若简化影响目标，报告而非隐藏。
4. 单次最多1小时；一次只改一个关键资源项，最多两轮有依据降配。先保存同原视角和目标Chase短序列、配置与资源；短smoke不标质量对标PASS。
5. DGGT修正参数入口和可选依赖后再做单路4帧原始前馈smoke，权重固定revision并下载后验证LFS hash。不得用GT辅助对齐结果标成严格纯视觉；不在此阶段引入扩散修复。

以上为下一步实施设计，尚未完成环境、转换器或模型运行。P2证据已证明现有基线的跨场景缺陷，尚不能决定OmniRe或DGGT哪个画质更好。
