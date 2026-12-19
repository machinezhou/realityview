# 当前状态

[第一阶段技术评审与视频](reports/phase1/review.md) · [运动、历史与尺度实测](reports/phase1/motion.md) · [总体设计](README.md) · [专项设计树](docs/design/README.md)

产品输入为前后左右四路真实鱼眼 RGB 与标定。保持显式几何和生成修复路线。GCD Direct 9000 步冻结，六路及 AnyView 多路扩展与微调暂停。实车审查与全部派生证据仅在本机受保护区保存。

- [机位对照](reports/phase1/follow.md) PASS。默认对照高 6 m、后移 10 m、下俯 21°、水平 110°。
- [DriveRender 官方 161](reports/phase1/driverender.md)生成工程 PASS，画质验收 FAIL。两步模型保留为候选。
- [AV2 路口](reports/phase1/av2_small.md)及同片段复核工程 PASS。四时刻原尺度比叠加逐帧高度校正更适合这段研究位姿。保留生成历史，静态补洞仍须验证遮挡。七路针孔、数据集位姿。四鱼眼产品闭环 NOT_RUN。
- 画质、空间与时间联合验收 FAIL。优先看本机 `runs/av2_time4/event.mp4` 的 4.9–5.6 秒与 6.8–7.8 秒。前一处货车可能出现的区域被填成路面，后一处静止轿车在近场拉长。可见像素数量不足以判断遮挡正确。

[磁盘配置](work/configs/resource_limits.json)已按授权更新，原阻碍解除。第一阶段与同片段复核已结束，未启动训练、大规模采集或多场景验证。按[对照协议](docs/design/validation/README.md)，下一步优先用配对真值核对前景遮挡和近车边界，再决定是否扩大范围。
