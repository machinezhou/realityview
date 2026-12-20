# 当前状态

[总体设计](README.md) · [专项设计树](docs/design/README.md) · [前期可行性评审与视频](reports/phase1/review.md)

## 当前进度

按[三阶段设计](docs/design/geometry/README.md)推进。第一阶段「保留观测」已完成本机全片核查，评审页、报告、原始像素回查接口与结果仅在受保护区。原生 RGB 是取色依据，特征只提供匹配候选。进入几何处理前逐路复核标定适用性、遮罩和弱匹配，隔离可疑时段，保留原图。

第二阶段「时空对应」已规划，[2.1–2.6 无生成对照](docs/design/validation/README.md#第二阶段无生成对照)尚未按新协议执行。下一项是 2.1，检验已知源深度和位姿时，真实可见的纹理能放对多少，还有哪些漏挡和空洞。第三阶段「生成补全」暂不启动。下列历史生成试验仅供定位问题。

## 下一步可复用的材料

- 查[配对实验](reports/phase1/paired.md)及 `runs/paired_study/`。核对 `inputs.json` 与 [鱼眼构造](work/scripts/paired_lenses.py)、[投影](work/scripts/paired_project.py)、[历史](work/scripts/paired_history.py)。同段 Town02 四路合成鱼眼共 101 帧、10 Hz。`lenses/` 以 BGR 保存。`source_truth/` 的 `d` 是沿射线距离，仅 2.1 使用，勿混入实例和类别。`poses.npz` 同时含标定与 `ego` 真值，纯视觉组只导出静态标定，不读取该整包。
- 目标侧 `target_truth/`、`follow_gt.mp4` 及其派生量只供独立评估。预览为中、低机位左右并排，默认用中机位。原配对单机位为 832×480，16∶9 取中央 832×468，按实录内参比较，裁切同步调整主点。
- 查[四路纯视觉对照](reports/phase1/vision.md)及 `runs/vision01/`，复核 `work/scripts/vision_isolate.sh` 和 `vision_odometry.py` 的输入隔离与位姿估计。旧投影和缓存先查依赖与配置，避免在纯视觉组引入研究真值。
- 复看 `runs/paired_study/diagnosis.mp4` 的 4.0–4.8 秒、6.3–6.5 秒定位背景穿透，再看同目录 `environment.mp4` 的 1.6–1.8、5.6–5.8 和 9.6–9.8 秒核查环境细节。`history_projection.mp4` 为旧历史补洞对照。`runs/vision01/comparison.mp4` 左右均为生成结果，不能充当无生成基线。

## 已有结论与边界

首版离线 Demo 仅使用前后左右四路真实鱼眼 RGB 视频与标定，车体运动由视觉估计，不依赖底盘信号。保留显式几何与生成修复。GCD Direct 9000 步冻结，六路及 AnyView 多路扩展与微调暂停。实车审查、参数与派生证据只在本机受保护区。实际投影定义、曝光同步和车辆基准仍需独立确认。

- [机位对照](reports/phase1/follow.md) PASS。默认高 6 m、后移 10 m、下俯 21°、水平 110°。高低机位保留作对照。
- [DriveRender 官方 161](reports/phase1/driverender.md)生成工程 PASS。两步模型可作修复候选，未达到产品演示要求。Pi3X 权重仅限非商业用途，生成权重与运动组件的商用授权尚未确认。
- [AV2 路口](reports/phase1/av2_small.md)及[同段复核](reports/phase1/motion.md)工程 PASS。七路针孔、研究位姿，保留四时刻原尺度对照。近处静止红车仍拉长。[货车复核](reports/phase1/paired.md#av2-货车事件更正)表明长方体含空处，不能据此确认漏车。
- 合成四鱼眼分别使用模拟器位姿和纯视觉位姿，生成工程均 PASS。单段平路直行 55 m，视觉估计终点偏差 0.80 m。两侧画面接近，均有车顶变形、标牌重画和远景幻觉，联合画质验收 FAIL。真实四路纯视觉闭环 NOT_RUN。

[六套方案复核](reports/phase1/stages.md)完成。未启动新训练或大规模采集。[资源配置](work/configs/resource_limits.json)保持不变。
