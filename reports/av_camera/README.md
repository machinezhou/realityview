# CARLA 复盘索引

[实验报告](review.md) · [完整归档](https://github.com/machinezhou/realityview/tree/f792c818349c80059fc20de0b86dd60b8bfa28d2/reports/av_camera/replay) · [SHA-256 清单](SHA256SUMS)

本轮 45 份视频均为 10 fps、41 帧，保留失败输出。36 份独立生成视频各附同名 NumPy 原始 RGB 数组，其余 9 份为同步对照。GitHub 如无法预览，请在文件页面下载原文件播放。复盘材料不表示画质验收通过。

## 相机诊断

四行对照从上到下为左前、前视、右前三路真值，三路生成，Follow 真值与原版及 250 步结果，冻结前视与冻结真值及生成。

|段号|同步对照|同机位|左前|右前|冻结首帧|
|---|---|---|---|---|---|
|004|[四行](https://github.com/machinezhou/realityview/blob/f792c818349c80059fc20de0b86dd60b8bfa28d2/reports/av_camera/replay/av_camera/val_scale004/controls.mp4)|[同机位](https://github.com/machinezhou/realityview/blob/f792c818349c80059fc20de0b86dd60b8bfa28d2/reports/av_camera/replay/av_camera/val_scale004/front.mp4)|[左前](https://github.com/machinezhou/realityview/blob/f792c818349c80059fc20de0b86dd60b8bfa28d2/reports/av_camera/replay/av_camera/val_scale004/front_left.mp4)|[右前](https://github.com/machinezhou/realityview/blob/f792c818349c80059fc20de0b86dd60b8bfa28d2/reports/av_camera/replay/av_camera/val_scale004/front_right.mp4)|[冻结](https://github.com/machinezhou/realityview/blob/f792c818349c80059fc20de0b86dd60b8bfa28d2/reports/av_camera/replay/av_camera/val_scale004/static.mp4)|
|007|[四行](https://github.com/machinezhou/realityview/blob/f792c818349c80059fc20de0b86dd60b8bfa28d2/reports/av_camera/replay/av_camera/val_scale007/controls.mp4)|[同机位](https://github.com/machinezhou/realityview/blob/f792c818349c80059fc20de0b86dd60b8bfa28d2/reports/av_camera/replay/av_camera/val_scale007/front.mp4)|[左前](https://github.com/machinezhou/realityview/blob/f792c818349c80059fc20de0b86dd60b8bfa28d2/reports/av_camera/replay/av_camera/val_scale007/front_left.mp4)|[右前](https://github.com/machinezhou/realityview/blob/f792c818349c80059fc20de0b86dd60b8bfa28d2/reports/av_camera/replay/av_camera/val_scale007/front_right.mp4)|[冻结](https://github.com/machinezhou/realityview/blob/f792c818349c80059fc20de0b86dd60b8bfa28d2/reports/av_camera/replay/av_camera/val_scale007/static.mp4)|
|013|[四行](https://github.com/machinezhou/realityview/blob/f792c818349c80059fc20de0b86dd60b8bfa28d2/reports/av_camera/replay/av_camera/val_scale013/controls.mp4)|[同机位](https://github.com/machinezhou/realityview/blob/f792c818349c80059fc20de0b86dd60b8bfa28d2/reports/av_camera/replay/av_camera/val_scale013/front.mp4)|[左前](https://github.com/machinezhou/realityview/blob/f792c818349c80059fc20de0b86dd60b8bfa28d2/reports/av_camera/replay/av_camera/val_scale013/front_left.mp4)|[右前](https://github.com/machinezhou/realityview/blob/f792c818349c80059fc20de0b86dd60b8bfa28d2/reports/av_camera/replay/av_camera/val_scale013/front_right.mp4)|[冻结](https://github.com/machinezhou/realityview/blob/f792c818349c80059fc20de0b86dd60b8bfa28d2/reports/av_camera/replay/av_camera/val_scale013/static.mp4)|
|024|[四行](https://github.com/machinezhou/realityview/blob/f792c818349c80059fc20de0b86dd60b8bfa28d2/reports/av_camera/replay/av_camera/val_scale024/controls.mp4)|[同机位](https://github.com/machinezhou/realityview/blob/f792c818349c80059fc20de0b86dd60b8bfa28d2/reports/av_camera/replay/av_camera/val_scale024/front.mp4)|[左前](https://github.com/machinezhou/realityview/blob/f792c818349c80059fc20de0b86dd60b8bfa28d2/reports/av_camera/replay/av_camera/val_scale024/front_left.mp4)|[右前](https://github.com/machinezhou/realityview/blob/f792c818349c80059fc20de0b86dd60b8bfa28d2/reports/av_camera/replay/av_camera/val_scale024/front_right.mp4)|[冻结](https://github.com/machinezhou/realityview/blob/f792c818349c80059fc20de0b86dd60b8bfa28d2/reports/av_camera/replay/av_camera/val_scale024/static.mp4)|

## 双路诊断

六格对照上排为前视、同步左后、Follow 真值，下排为屏蔽、正确左后、错配左后。另附同源复制及左前视对照。建议先看 015、020、022 的开头一秒及末帧。

|段号|同步对照|正确左后|错配左后|同源复制|左前双路|
|---|---|---|---|---|---|
|015|[六格](https://github.com/machinezhou/realityview/blob/f792c818349c80059fc20de0b86dd60b8bfa28d2/reports/av_camera/replay/av_pair_v3/val_scale015/event.mp4)|[正确](https://github.com/machinezhou/realityview/blob/f792c818349c80059fc20de0b86dd60b8bfa28d2/reports/av_camera/replay/av_pair_v3/val_scale015/correct.mp4)|[错配](https://github.com/machinezhou/realityview/blob/f792c818349c80059fc20de0b86dd60b8bfa28d2/reports/av_camera/replay/av_pair_v3/val_scale015/wrong.mp4)|[同源](https://github.com/machinezhou/realityview/blob/f792c818349c80059fc20de0b86dd60b8bfa28d2/reports/av_camera/replay/av_dup/val_scale015.mp4)|[左前](https://github.com/machinezhou/realityview/blob/f792c818349c80059fc20de0b86dd60b8bfa28d2/reports/av_camera/replay/av_near/val_scale015.mp4)|
|020|[六格](https://github.com/machinezhou/realityview/blob/f792c818349c80059fc20de0b86dd60b8bfa28d2/reports/av_camera/replay/av_pair_v3/val_scale020/event.mp4)|[正确](https://github.com/machinezhou/realityview/blob/f792c818349c80059fc20de0b86dd60b8bfa28d2/reports/av_camera/replay/av_pair_v3/val_scale020/correct.mp4)|[错配](https://github.com/machinezhou/realityview/blob/f792c818349c80059fc20de0b86dd60b8bfa28d2/reports/av_camera/replay/av_pair_v3/val_scale020/wrong.mp4)|[同源](https://github.com/machinezhou/realityview/blob/f792c818349c80059fc20de0b86dd60b8bfa28d2/reports/av_camera/replay/av_dup/val_scale020.mp4)|[左前](https://github.com/machinezhou/realityview/blob/f792c818349c80059fc20de0b86dd60b8bfa28d2/reports/av_camera/replay/av_near/val_scale020.mp4)|
|022|[六格](https://github.com/machinezhou/realityview/blob/f792c818349c80059fc20de0b86dd60b8bfa28d2/reports/av_camera/replay/av_pair_v3/val_scale022/event.mp4)|[正确](https://github.com/machinezhou/realityview/blob/f792c818349c80059fc20de0b86dd60b8bfa28d2/reports/av_camera/replay/av_pair_v3/val_scale022/correct.mp4)|[错配](https://github.com/machinezhou/realityview/blob/f792c818349c80059fc20de0b86dd60b8bfa28d2/reports/av_camera/replay/av_pair_v3/val_scale022/wrong.mp4)|[同源](https://github.com/machinezhou/realityview/blob/f792c818349c80059fc20de0b86dd60b8bfa28d2/reports/av_camera/replay/av_dup/val_scale022.mp4)|[左前](https://github.com/machinezhou/realityview/blob/f792c818349c80059fc20de0b86dd60b8bfa28d2/reports/av_camera/replay/av_near/val_scale022.mp4)|
|025|[六格](https://github.com/machinezhou/realityview/blob/f792c818349c80059fc20de0b86dd60b8bfa28d2/reports/av_camera/replay/av_pair_v3/val_scale025/event.mp4)|[正确](https://github.com/machinezhou/realityview/blob/f792c818349c80059fc20de0b86dd60b8bfa28d2/reports/av_camera/replay/av_pair_v3/val_scale025/correct.mp4)|[错配](https://github.com/machinezhou/realityview/blob/f792c818349c80059fc20de0b86dd60b8bfa28d2/reports/av_camera/replay/av_pair_v3/val_scale025/wrong.mp4)|[同源](https://github.com/machinezhou/realityview/blob/f792c818349c80059fc20de0b86dd60b8bfa28d2/reports/av_camera/replay/av_dup/val_scale025.mp4)|[左前](https://github.com/machinezhou/realityview/blob/f792c818349c80059fc20de0b86dd60b8bfa28d2/reports/av_camera/replay/av_near/val_scale025.mp4)|
|026|[六格](https://github.com/machinezhou/realityview/blob/f792c818349c80059fc20de0b86dd60b8bfa28d2/reports/av_camera/replay/av_pair_v3/val_scale026/event.mp4)|[正确](https://github.com/machinezhou/realityview/blob/f792c818349c80059fc20de0b86dd60b8bfa28d2/reports/av_camera/replay/av_pair_v3/val_scale026/correct.mp4)|[错配](https://github.com/machinezhou/realityview/blob/f792c818349c80059fc20de0b86dd60b8bfa28d2/reports/av_camera/replay/av_pair_v3/val_scale026/wrong.mp4)|[同源](https://github.com/machinezhou/realityview/blob/f792c818349c80059fc20de0b86dd60b8bfa28d2/reports/av_camera/replay/av_dup/val_scale026.mp4)|[左前](https://github.com/machinezhou/realityview/blob/f792c818349c80059fc20de0b86dd60b8bfa28d2/reports/av_camera/replay/av_near/val_scale026.mp4)|

## 统计与运行证据

[相机](scores.json) · [双路](pair.json) · [同源](duplicate.json) · [邻视](near.json) · [第一次失败](https://github.com/machinezhou/realityview/tree/f792c818349c80059fc20de0b86dd60b8bfa28d2/reports/av_camera/replay/av_pair) · [第二次失败](https://github.com/machinezhou/realityview/tree/f792c818349c80059fc20de0b86dd60b8bfa28d2/reports/av_camera/replay/av_pair_v2)

各运行目录含执行记录、资源采样、日志与输出记录。本机路径在日志中替换为占位符。归档覆盖本轮新生成的结果，复用的历史基线在对照视频中展示。训练数据集、模型权重与运行环境不在归档范围内。

下载复盘分支后可在仓库根目录校验全部 146 份文件。

```bash
cd reports/av_camera/replay
sha256sum -c SHA256SUMS
```
