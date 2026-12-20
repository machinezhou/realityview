# 当前状态

[第一阶段评审与视频](reports/phase1/review.md) · [配对遮挡与环境核查](reports/phase1/paired.md) · [总体设计](README.md) · [专项设计树](docs/design/README.md)

首版离线 Demo 仅使用前后左右四路真实鱼眼 RGB 视频与标定，车体运动由视觉估计，不依赖底盘信号。保留显式几何与生成修复。GCD Direct 9000 步冻结，六路及 AnyView 多路扩展与微调暂停。实车审查、参数与派生证据只在本机受保护区。实际投影定义、曝光同步和车辆基准仍需独立确认。

- [机位对照](reports/phase1/follow.md) PASS。默认高 6 m、后移 10 m、下俯 21°、水平 110°。高低机位保留作对照。
- [DriveRender 官方 161](reports/phase1/driverender.md)生成工程 PASS。两步模型可作修复候选，未达到产品演示要求。
- [AV2 路口](reports/phase1/av2_small.md)及[同段复核](reports/phase1/motion.md)工程 PASS。七路针孔、研究位姿，保留四时刻原尺度对照。近处静止红车仍拉长。[货车复核](reports/phase1/paired.md#av2-货车事件更正)表明长方体含空处，不能据此确认漏车。
- 四光心合成鱼眼、模拟器位姿、估深、运动和生成工程 PASS。画面、空间与时间联合验收 FAIL。原生配对真值确认背景穿透，四个种子下前景颜色扩张均有外溢，标线和杆体仍被重画。真实四路纯视觉闭环 NOT_RUN。

先看本机 `runs/paired_study/diagnosis.mp4` 的 4.0–4.8 秒和 6.3–6.5 秒，再看同目录 `environment.mp4` 的 1.6–1.8、5.6–5.8 和 9.6–9.8 秒。前者定位前景错写，后者定位环境细节与时间误差。

[资源配置](work/configs/resource_limits.json)已按授权调整，原磁盘阻碍解除。第一阶段及小样核查完成，未启动训练、大规模采集和多场景扩展。下一步按[对照协议](docs/design/validation/README.md)先分开核验不同运动物体的遮挡与静态环境纹理。暂不默认开启几何历史或前景给色。
