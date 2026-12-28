# 2.13 固定片的 Difix 与 nuScenes

[实验索引](../README.md) · [2.12 原片](corr32.md) · [两路回执](style33.json)

2026-12-28，Town04 固定片，离线展示，未改 M。工程 PASS，交通结构与灯态综合验收 FAIL。两路均逐帧处理，未采用时序修复。

[独立处理](../../white/diagnostics/style33.py)逐张校验 `runs/corr32pick/boundary/` 的 100 帧无损 PNG。沿用 [Difix 设置与许可](difix01.md)和 [REGEN 权重及来源](style28.md#输入环境及权重)，FP32、种子 4127。两路输出封存后，[审查脚本](../../white/diagnostics/style33_review.py)读取 CARLA 参考、灯态和几何。对比在 `runs/style33review/compare.mp4`。[串联](../../white/diagnostics/style33_chain.py)另把同一批 Difix 无损输出交给相同的 REGEN nuScenes，成片在 `runs/style33chain/Difix-nuScenes.mp4`，封存 SHA-256 为 `60c838c10602c262515b76dd71050748ac24934546f2280396474b8840da1370`。全部 10 秒，10 fps，原图 1280×720。仅本地研究使用。

- 000–002 的参考右墙连续。M 仍有错位，Difix 把暗块描绘成了小车状物体。049 的远处山坡变成楼群，右车阴影依然断开。083–087 的蓝车轮廓更清楚，轮毂、车窗和背景纹理在连续帧中变化。直接 nuScenes 保留了较多模糊。串联版 084–086 的右车与长阴影仍断开。
- 按 2.12 的有效回采口径，99 对相邻帧全图 RGB 误差变化为 M 2.15、Difix 4.35、nuScenes 2.84。周车外 24 像素内的背景为 3.40、4.74、3.79。风格和高频纹理也影响这些数值，不能据此推断拖影消除比例。
- 直接查看 041–045、049、061–065，并沿用 [2.8 灯区](../../white/diagnostics/style28_review.py)统计 20 帧亮与 78 帧灭时的红色均值差。CARLA 为 39.80，M 为 20.77，Difix 为 22.52，nuScenes 为 −0.53，串联为 −8.44。后两路均未保留该位置应有的变亮关系。

有界执行器实测 Difix、直接 nuScenes、串联第二步分别用 121.26、15.25、19.27 秒，含桌面全卡采样峰值分别为 14,113、3,116、3,120 MiB。串联第二步计入编码和回读。未做训练、实景迁移或主线接入。
