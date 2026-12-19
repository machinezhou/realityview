# 当前状态

[第一阶段技术评审、视频位置及资源](reports/phase1/review.md) · [总体设计](README.md) · [专项设计树](docs/design/README.md)

四路真实鱼眼为产品输入，允许显式几何。GCD Direct 9000 步冻结，六路及 AnyView 多路与微调暂停。无训练或后台采集。实车审查与所有衍生证据只在本机受保护区保存。

- [同步机位](reports/phase1/follow.md)工程 PASS。保留 6 m 高、后移 10 m、下俯 21°、水平 110° 为默认对照。
- [DriveRender 官方 161](reports/phase1/driverender.md)生成工程 PASS，画质验收 FAIL。保留两步模型作候选。
- [AV2 诊断](reports/phase1/av2_small.md)工程 PASS。单路口四组短样及高度先验连续样片已复核。测深尺度影响明显，近车拉伸和标线改写仍在。共享数据集位姿，七路针孔。四路产品闭环 NOT_RUN。
- 按用户授权已更新[项目磁盘配置](work/configs/resource_limits.json)，其他限制不变。先在同一路口隔离运动掩膜和历史补洞的影响。

按[对照协议](docs/design/validation/README.md)保留单变量验证顺序。先复核尺度和动态可见性，再比较历史几何与生成状态。扩大范围前仍需独立样本与连续画面证据。
