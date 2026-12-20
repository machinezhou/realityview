# 当前状态

[总体设计](README.md) · [专项设计树](docs/design/README.md) · [第二阶段六轮](reports/phase2/space.md) · [上版全帧恢复](reports/phase2/recovery.md) · [原始转弯复核](reports/phase2/transfer.md) · [估深与空间复核](reports/phase2/night.md)

## 阶段结论

第一阶段观测保留和回查已完成。第二阶段两个课题已接回[8 米 Follow](docs/design/follow/README.md)，完成 Town02 直行和 Town01 右转的纯视觉重建及模拟器距离与位姿对照。工程、来源、时间轴和 30 项测试 PASS。整景空间正确性、纹理完整性和时间连续性 FAIL。第三阶段 NOT_RUN，未授权。GCD Direct 9000 步冻结，六路与 AnyView 多路扩展和微调暂停。DriveRender 保留为后续候选。

本机先看 `runs/night01/final_8m.mp4`。同输入纯视觉前后对照见 `runs/night01/comparison_8m.mp4`，模拟器几何下与上版的对照见 `runs/night01/research_8m.mp4`。逐帧入口为 `runs/night01/index.html`。各合片均分两段独立章节。实车资料保留在受保护区。

## 结果和后续重点

产品条件仅用四路 RGB、标定和时序。相同射线平均相对距离误差从直行 12.15%、右转 7.30% 降至 5.82%、5.05%。相对以单时刻估深重跑的上版，整幅未知率从 47.19%、64.88% 降到 21.31%、29.49%，含自车。有限距离环境中来源类别与深度均符合要求的比例仅 45.79%、54.75%。

模拟器几何下，原版已定位的 547 个前车历史路面误填已全部撤回，仍有其他穿透与误删。桥边草坡指定点在研究组已找回，纯视觉将 49.19 米估成 10.66 米，历史投影出画。后续优先查远处低纹理表面的尺度、局部平面压平路缘、车体轮廓误删和跨帧跳变。两条路线均已用于开发，泛化需另行独立验证。本轮止于第二阶段，等待视频评审。执行边界见[长期规则](AGENTS.md)和[资源配置](work/configs/resource_limits.json)。
