# P2 多场景验证里程碑

[10秒转弯固定跟随视频](geometry-oracle-turn-10s.mp4)，200帧/20fps，1920×1080拼接（核心960×540）。副本来源runs/20261214_095656_p2_b_follow/demo.mp4；SHA-256：d85bf61d5571330e763d1a5ca5e51a52df1f249266cae679f180f871d2c3f135。

代表三场景同配置验证完成，**不是最终画质验收**。启动缺图、天空接缝、道路偏色和树木碎片仍明显；自由环绕还会被近处建筑遮挡。完整结果见[报告](../../reports/p2/multiscene.md)。

AV2 Sensor val log 02a00399-3857-444e-8db3-a8f58489c394，©2021 Argo AI LLC，CC BY-NC-SA 4.0。使用RGB、LiDAR、标定、GT pose及3D boxes，属于Geometry Oracle，不是Camera-only或生成式补全。上游niconielsen32/open-reality-view commit80a0db0812f22ba6ab5bfdb43d74a93427f7ce4b，PolyForm Noncommercial 1.0.0；Depth Anything V2 Small，Apache-2.0。自车程序模型、其他车辆模板沿用P1。
