# RealityView 实验报告

[项目首页](../README.md) · [当前进度](../STATUS.md) · [设计总目录](../docs/design/README.md)

|阶段|主要报告|补充实验|
|---|---|---|
|01 数据与白模|[配对及可见性验收](white/phase1_review.md)|[初始配对](white/pair01.md) · [灯态与标线](white/pair05.md) · [静态层](white/static06.md)|
|02 生成诊断|[初次训练](white/fit01.md) · [五项改造](white/gen02.md)|[细节传递](white/detail01.md) · [射线纠偏](white/ray02.md)|
|2.1 训练充分性|[单帧、四帧与整段拟合](white/memorize02.md)|拟合组只用于诊断|
|2.2 千帧|[多场景训练](white/multi01.md)|跨地图验证|
|2.3 万帧|[S 与 M 容量对照](white/m23.md)|[S 模型、采集与标定](white/s23.md)|
|2.3 背景模糊|[架构复审](white/architecture_review.md) · [坐标修正](white/coordinates.md)|[冻结权重追踪与分辨率对照](white/trace.md) · [细节还原与扩散](white/appearance_review.md)|
|2.3 选点与细节|[重放深度强制取样](white/gt_sample01.md) · [独立选点训练与验证](white/selector01.md)|[单路选点与平均化](white/depth_choice.md)|
|2.3 建筑墙面|[独立几何纠偏与纹理重建](white/wall01.md)|当前与历史鱼眼对照，无训练|
|2.3 生成式修复|[Fixer 与 Difix 同帧对照](white/fixer01.md) · [Difix 五帧对照](white/difix01.md)|冻结 M，含算力实测及关键区域保护对照|
|2.4 四万帧|[扩量与磁盘核查](white/stage24.md) · [恢复与验收](white/resume24.md) · [侧向停车对照](white/lot24.md)|采配覆盖、训练选优、仿真与实景冻结回放、恢复前核查|
|2.5 侧方补训|[侧方车辆结构补训](white/side25.md)|四万帧 M 接续、原场景回放、独立停车与实景核验|
|2.5 结构诊断|[从鱼眼到第三人称的逐层读图](white/layers.md)|冻结补训 M，同一辆车的 44 个模块、单格与邻域对照|
|2.6 白模与读取|[白模重建、缓存清理与覆盖评估](white/rebuild26.md)|训练缓存逐字节核验、无缓存读取、几何缺口和待评审补采方案|
|2.7 周车覆盖|[补采和 M 续训](white/expand27.md) · [冻结对照](white/expand27.md#冻结对照) · [实景核验](white/expand27.md#实景冻结核验)|同实例覆盖、最佳与末轮回放、车内强边与背景退步|
|2.8 同片审查|[冻结写实化与右墙错投](white/style28.md)|同一段 100 帧，源视角遮挡、分支依赖与独立后处理|
|2.9 源视角遮挡|[四路 C4 和 D4 冻结回放](white/occlusion29.md)|同片右墙、蓝车与路面、侧车、灯态和 nuScenes 对照|
|2.10 两侧车辆拖影|[远景错投、历史回采和遮挡区](white/trail30.md)|固定片逐支路扰动、两段开发片、[冻结回执](white/trail30.json)|
|2.11 轮廓外残影|[车窗错投、主干扩散与误挡](white/echo31.md)|固定片逐层干预、10 段开发片、[冻结回执](white/echo31.json)|
|2.12 跨帧几何与特征归属|[误挡、车身扩散与分类反证](white/corr32.md)|固定片冻结干预、10 段开发片、[冻结回执](white/corr32.json)|
|2.13 固定片后处理|[Difix 与 nuScenes](white/style33.md)|直接处理、串联和[冻结回执](white/style33.json)|
|2.14 城市路口 20 秒|[冻结 M 与写实化展示](white/city34.md)|Town05 连续回放、独立单帧模型与视频扩散|
|2.15 城市道路两段回放|[NeuralSRender 主路与右转](white/city35.md)|Town03、Town01 各 20 秒和[运行摘要](white/city35.json)|
|2.16 周车细节与历史残留|[固定片取样、细节门控与历史位置](white/path36.md)|同条件训练片回放、Town03 反例与[冻结回执](white/path36.json)|

V1.1 报告和轻量证据集中在 [white/](white/)。报告中的实现、行号和结论对应各自记录的版本，实验建议不构成执行授权。现行方案查[设计总目录](../docs/design/README.md)。旧路线证据保留原路径，见[历史归档](../docs/archive/README.md)。
