# 当前状态

[总体设计](README.md) · [专项设计树](docs/design/README.md) · [第二阶段六轮](reports/phase2/space.md) · [8 米全环境对照](reports/phase2/environment.md)

## 阶段结论

第一阶段观测保存和回查已完成。第二阶段无生成对照及 8 米全环境复核已执行，工程 PASS，整景空间正确性、真实纹理完整度与联合时序 FAIL，等待评审。第三阶段 NOT_RUN，未授权。GCD Direct 9000 步冻结，六路与 AnyView 多路扩展和微调暂停。DriveRender 保留为后续候选。

[机位](docs/design/follow/README.md)固定后移 8 米，高 6 米，下俯 21°，水平视场 110°。本机直接看 `runs/space01/review/environment_8m/compare.mp4`，左为上一版路面改进，右为全环境版本。单画面在同目录 `after.mp4`。原六轮评审入口和历史实验均保留。实车资料仅在受保护区。

## 阻碍和下一步

Town02 单段直路在模拟器源距离和位姿条件下，整幅画面空缺从 31.32% 降至 20.24%，包含自车留空。主要新增植被和人行道。没有同位 Follow 真值，新增覆盖不能等同于正确覆盖。过车附近和车顶仍有大洞与原有背景穿透。运动边界、护栏后的地面、天空交界与历史颜色稳定性仍须复核。转弯、坡道、纯视觉距离和位姿、实车行驶条件下的本次增益未验证。

停在第二阶段评审点。后续优先验证前景遮挡、低置信历史取色与视觉几何误差。产品仅用四路 RGB、标定及视频时序。执行边界见[长期规则](AGENTS.md)和[资源配置](work/configs/resource_limits.json)。
