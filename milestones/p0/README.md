# P0 里程碑视频

[geometry-oracle-40ticks.mp4](geometry-oracle-40ticks.mp4) 是 2026-12-14 P0 PASS 的视频副本，与 `runs/20261214_082431_p0_av2_light_5070ti/demo.mp4` 字节级一致。SHA-256：`16e1f8a28777253b75dcb5daf77653a3bf8ecbf66bd5379e4e4e59a96ca5fc6e`。

- 40帧、20fps、2秒，1920×1080 拼接画布；核心第三人称视图为 960×540。
- 使用 Argoverse 2 Sensor Dataset 验证集 log `d5fa4d54-74ba-369c-a758-636441ad7f07` 的相机、LiDAR、标定、GT pose 和3D boxes。数据：© 2021 Argo AI, LLC，CC BY-NC-SA 4.0。
- 渲染代码：niconielsen32/open-reality-view，commit `80a0db0812f22ba6ab5bfdb43d74a93427f7ce4b`，PolyForm Noncommercial 1.0.0。深度模型 Depth Anything V2 Small，Apache-2.0。
- 这是 Geometry Oracle 短片，不是 Camera-Only、生成式补全或长片画质验收。开头场景尚未建立，画面存在几何空洞和碎片。
- 完整验收、配置和复现证据见 [P0 运行报告](../../reports/p0/p0_run.md) 和 [视觉检查](../../reports/p0/p0_visual_review.md)。
