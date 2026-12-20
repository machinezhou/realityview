# 当前状态

[总体设计](README.md) · [专项设计树](docs/design/README.md) · [第二阶段六轮](reports/phase2/space.md) · [8 米自车误判复核](reports/phase2/environment.md#自车误判复核)

## 阶段结论

第一阶段观测保存和回查已完成。第二阶段无生成对照及 8 米自车误判修正已执行，自车隔离和既有保护回归 PASS，整景空间正确性、真实纹理完整度与时序 FAIL，等待评审。第三阶段 NOT_RUN，未授权。GCD Direct 9000 步冻结，六路与 AnyView 多路扩展和微调暂停。DriveRender 保留为后续候选。

[机位](docs/design/follow/README.md)固定后移 8 米，高 6 米，下俯 21°，水平视场 110°。本机看 `runs/space01/review/body_8m/compare.mp4`。左为全环境版，右为自车隔离版。第 5.5 秒右侧人行道黑块恢复 83.02%。原评审入口与历史实验保留，实车资料仅在受保护区。

## 阻碍和下一步

Town02 单段直路，在模拟器源距离和位姿下整幅未知率 19.89%，包含自车留空。无同位 Follow 真值。右上方有植被类触发运动保护的疑点，护栏附近仍有黑条。过车、车顶穿透及部分新增位置的跨帧矛盾尚未解决。转弯、坡道、纯视觉几何和实车行驶场景未验证本次增益。

停在第二阶段评审点。后续优先核对静态环境误拦与真实动态遮挡。产品仅用四路 RGB、标定及视频时序。执行边界见[长期规则](AGENTS.md)和[资源配置](work/configs/resource_limits.json)。
