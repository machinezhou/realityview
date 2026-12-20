# 当前状态

[总体设计](README.md) · [专项设计树](docs/design/README.md) · [第二阶段六轮](reports/phase2/space.md) · [8 米全帧恢复](reports/phase2/recovery.md)

## 阶段结论

第一阶段观测保存和回查已完成。第二阶段无生成对照、8 米误拦调查和全帧修复已执行。工程、来源隔离回放及 18 项回归测试 PASS，整景空间正确性、真实纹理完整度与时序 FAIL。第三阶段 NOT_RUN，未授权。GCD Direct 9000 步冻结，六路与 AnyView 多路扩展和微调暂停。DriveRender 保留为后续候选。

[机位](docs/design/follow/README.md)固定后移 8 米、高 6 米、下俯 21°、水平视场 110°。本机看 `runs/space01/review/recovered_8m/from_first.mp4`。本轮增量单看同目录 `compare.mp4`，最终单片为 `after.mp4`。实车资料仅在受保护区。

## 阻碍和下一步

Town02 同段直路，在模拟器源距离和位姿下，整幅未知率从最早 8 米的 30.58%、本轮开始前的 19.87% 降至 18.20%，包含自车。新增 674,253 像素次，92.15% 通过严格深度检查，未覆盖车辆标签。树缘错位、护栏后条纹、车顶穿透及相邻帧跳变仍存在。上一轮有遮挡或画外证据的点中仍有 475 个被误填。

停在第二阶段评审点。后续优先核对多层表面错选及未恢复的视线误拦。需在独立路段、转弯、坡道和真实交通中验证迁移。产品仅用四路 RGB、标定及视频时序。执行边界见[长期规则](AGENTS.md)和[资源配置](work/configs/resource_limits.json)。
