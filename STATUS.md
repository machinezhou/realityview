# 当前状态

[第一阶段评审与视频](reports/phase1/review.md) · [四鱼眼纯视觉对照](reports/phase1/vision.md) · [配对遮挡与环境核查](reports/phase1/paired.md) · [总体设计](README.md) · [专项设计树](docs/design/README.md)

首版离线 Demo 仅使用前后左右四路真实鱼眼 RGB 视频与标定，车体运动由视觉估计，不依赖底盘信号。保留显式几何与生成修复。GCD Direct 9000 步冻结，六路及 AnyView 多路扩展与微调暂停。实车审查、参数与派生证据只在本机受保护区。实际投影定义、曝光同步和车辆基准仍需独立确认。

- [机位对照](reports/phase1/follow.md) PASS。默认高 6 m、后移 10 m、下俯 21°、水平 110°。高低机位保留作对照。
- [DriveRender 官方 161](reports/phase1/driverender.md)生成工程 PASS。两步模型可作修复候选，未达到产品演示要求。Pi3X 权重仅限非商业用途，生成权重与运动组件的商用授权尚未确认。
- [AV2 路口](reports/phase1/av2_small.md)及[同段复核](reports/phase1/motion.md)工程 PASS。七路针孔、研究位姿，保留四时刻原尺度对照。近处静止红车仍拉长。[货车复核](reports/phase1/paired.md#av2-货车事件更正)表明长方体含空处，不能据此确认漏车。
- 合成四鱼眼分别使用模拟器位姿和纯视觉位姿，生成工程均 PASS。单段平路直行 55 m，视觉估计终点偏差 0.80 m。两侧画面接近，均有车顶变形、标牌重画和远景幻觉，联合画质验收 FAIL。真实四路纯视觉闭环 NOT_RUN。

先看本机 `runs/vision01/comparison.mp4`，左侧使用模拟器位姿，右侧只用四路视频与标定。对照 `runs/paired_study/diagnosis.mp4` 的 4.0–4.8 秒和 6.3–6.5 秒定位前景错写，再看同目录 `environment.mp4` 的 1.6–1.8、5.6–5.8 和 9.6–9.8 秒核查环境细节。

[六套方案复核](reports/phase1/stages.md)完成。当前处于[保留观测](docs/design/geometry/README.md)阶段，已执行本机全片核查，评审材料与结果仅在受保护区。原生颜色作为回查依据，切面和特征按用途分别验收。下一步先复核标定适用性、遮罩边界及弱匹配条件，再决定哪些观测可用于无生成的时空对应。按[对照协议](docs/design/validation/README.md)单独验证补全。未启动新训练或大规模采集。[资源配置](work/configs/resource_limits.json)保持不变。
