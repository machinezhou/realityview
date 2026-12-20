# 当前状态

[总体设计](README.md) · [专项设计树](docs/design/README.md) · [第二阶段六轮](reports/phase2/space.md) · [8 米全帧恢复](reports/phase2/recovery.md) · [Town01 未使用路段验证](reports/phase2/transfer.md)

## 阶段结论

第一阶段观测保存和回查已完成。第二阶段无生成对照、8 米全环境恢复及独立路线验证已执行。工程、来源隔离回放及 21 项测试 PASS，整景空间正确性、纹理完整性与时间连续性 FAIL。第三阶段 NOT_RUN，未授权。GCD Direct 9000 步冻结，六路与 AnyView 多路扩展和微调暂停。DriveRender 保留为后续候选。

[机位](docs/design/follow/README.md)固定后移 8 米、高 6 米、下俯 21°、水平视场 110°。本机优先看 `runs/transfer01_turn/review/compare.mp4`，直行原版看 `runs/transfer01_straight/review/compare.mp4`。各目录中 `checked.mp4` 为重建单片，`inputs.mp4` 为四路鱼眼。实车资料仅在受保护区。

## 阻碍和下一步

在模拟器源距离和位姿下，Town01 新路段原版直行整幅未知率 20.60%，加入水平转弯坐标换算后另一段为 26.16%，均含自车。参数在看新片之前固定。两段均有车辆穿透、道路外环境缺失与时序跳变。转弯片最后一层将 547 个历史道路像素次填到了红色前车上。两段的场景与车辆不同，差值不能单独归因于转弯。只验证了水平路段，未证明跨场景通用。

停在第二阶段评审点。后续优先检查车辆上部及反遮挡、多层表面误选和历史纹理误用。本次路线已用于评估，后续若据此修改规则需另设独立测试。产品仅用四路 RGB、标定及视频时序。执行边界见[长期规则](AGENTS.md)和[资源配置](work/configs/resource_limits.json)。
