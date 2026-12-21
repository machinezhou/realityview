# 当前状态

[总体设计](README.md) · [专项设计树](docs/design/README.md) · [第二阶段六轮](reports/phase2/space.md) · [上版全帧恢复](reports/phase2/recovery.md) · [原始转弯复核](reports/phase2/transfer.md) · [估深与空间复核](reports/phase2/night.md)

## 阶段结论

第一阶段观测保留和回查已完成。第二阶段两个课题已接回[8 米 Follow](docs/design/follow/README.md)，完成 Town02 直行和 Town01 右转的纯视觉重建及模拟器距离与位姿对照。工程、来源、时间轴和 30 项测试 PASS。整景空间正确性、纹理完整性和时间连续性 FAIL。第三阶段 NOT_RUN，未授权。GCD Direct 9000 步冻结，六路与 AnyView 多路扩展和微调暂停。DriveRender 保留为后续候选。

本机先看 `runs/night01/final_8m.mp4` 和逐帧入口 `runs/night01/index.html`。同输入纯视觉前后对照见 `runs/night01/comparison_8m.mp4`。固定视觉位姿、只替换源距离的对照见 `runs/depthswap/follow_8m.mp4`。[深度对照](reports/phase2/night.md#固定视觉位姿只替换源距离)与 `runs/night01/research_8m.mp4` 用途不同，后者两侧都用模拟器距离和位姿，比较投影算法。合片均为两段独立章节。视频、权重与完整数据留在本机，实车资料只保留在受保护区。

## 结果和后续重点

产品条件仅用四路 RGB、标定和时序。相同射线平均相对距离误差从直行 12.15%、右转 7.30% 降至 5.82%、5.05%。相对以单时刻估深重跑的上版，整幅未知率从 47.19%、64.88% 降到 21.31%、29.49%，含自车。有限距离环境中来源类别与深度均符合要求的比例仅 45.79%、54.75%。

仅换为模拟器源距离后，整幅未知率为 19.18%、27.08%，环境一致率升至 70.30%、72.09%。整体留黑变化小，空间误差仍会影响遮挡和时序。草坡指定点的 49.19 米在 Pi3X 原始输出换算后已只有 10.73 米，后续以 10.66 米通过。车辆穿透、误删、远景和跨帧跳变仍未解决。两条路线均已用于开发，泛化需另行独立验证。

## 下一步

保持当前 8 米纯视觉无生成版本。第三阶段等待明确授权，过往实验与执行时段不延续授权。授权后优先核对[原生 DriveRender 条件](docs/design/geometry/README.md#生成端输入与输出)，比较无生成与原生整帧输出。暂不做生成后原图回贴或区域拼接。单独核查已观测细节被改写、车辆身份变化和切窗跳变。执行边界见[长期规则](AGENTS.md)和[资源配置](work/configs/resource_limits.json)。
