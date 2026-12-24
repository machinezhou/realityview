# 第四阶段 · 正式接入长短间隔与上方局部校正

2026-12-22 · [有效设计](../../docs/archive/retired/depth/README.md#45-针对性优化) · [间隔全片表](interval/overview.csv) · [组合全片表](canopy/overview.csv)

**当前 8 米无生成 Follow 版本为 `mixlocal`。** 第一项采用 `prefer`，第二项采用向上重叠区域的局部倍率 `local`。第三项局部表面传播、第四项对已占位置重新选择历史来源都不接入。原近地规则不变。保留原始对照 A、历史代码、封存输入和失败样本。

## 正式入口

[运行脚本](../../work/scripts/follow8/run.sh)从项目根目录启动。首个参数选择数据清单，第二个参数指定尚未使用的运行名。默认依次运行源距离与投影。可显式指定 `source` 只运行前者，或 `render` 从同一运行名已封存的源距离继续。已完成的阶段拒绝覆盖。每个阶段经[有界执行器](../../work/scripts/bounded_run.py)和[项目资源配置](../../work/configs/resource_limits.json)运行。

```bash
bash work/scripts/follow8/run.sh straight example
bash work/scripts/follow8/run.sh turn example
.conda/envs/g3_train/bin/python -IB work/scripts/follow8/check.py example
```

- 前置条件为本机冻结的 10 Hz 四路相机输入、标定、视觉位姿和估深预测。直行的同期预测来自 `runs/space01/depth`，右转来自 `runs/night01_turn/depth`。短间隔、广角和运动来自各自的 `runs/night01_<路线>/{joint,wide,motion}`。长间隔来自 `runs/phase4_4a/<路线>/gpu_long` 的[视觉长间隔分支](../../work/scripts/controls/window.py)。两种间隔使用同一 Pi3X 权重和视觉轨迹。复用本机已有预测，无需重新采集或训练。
- [源距离](../../work/scripts/follow8/depth.py)在单独的纯视觉挂载中工作。它不依赖实验排名、目标图、真值类别、旧间隔输出或第三、第四项实验。相机清单决定读取的数据，算法不按路线选择阈值。每帧保存两项决策后的数组摘要和最终距离文件。上方只改已有测量，支持不足时收缩到原始广角尺度。
- [投影](../../work/scripts/follow8/render.py)在另一个进程中核对相机、位姿、代码和距离指纹，复用[冻结投影步骤](../../work/scripts/controls/replay.py)。输出在 `runs/follow8_<运行名>_<路线>/`。其中 `frames/` 保存无损 BGR、来源编号、帧龄、光轴深度和状态，`follow_8m.mp4` 用于播放。未修改第二阶段脚本或其输出。
- [只读核对](../../work/scripts/follow8/check.py)单独读取[间隔回执](interval/receipt.json)及[上方回执](canopy/receipt.json)对应的本机 `runs/phase4_5a` 与 `runs/phase4_5b` 封存记录。上游运行不读取这些评估文件。只检查距离时加 `--sources-only`。不依赖开发片的[规则测试](../../work/scripts/follow8/test_depth.py)覆盖主分支与回退、方向局部性、稀疏与分歧、有效区域和越界处理。

## 指标与边界

沿用原对照的开发片统计。两条路线各 101 帧，计 68,814,380 个有效非自车目标位置。空间通过要求有效来源、类别正确且深度偏差不超过 20 厘米与真实光轴深度 2% 中的较大值。严格通过另要求同实例且三通道绝对差之和不超过 45。

|方案|空间通过|严格通过|相对 A 的空间净增|相对 A 的缺口变化|
|---|---:|---:|---:|---:|
|冻结原版 A|49.82%|31.42%|0|0|
|第一项 prefer|51.22%|32.32%|+958,022|+140,421|
|正式组合 mixlocal|51.50%|32.55%|+1,153,931|−97,998|

第二项相对第一项在直行多 196,654 次空间通过，右转少 745 次。两项合计相对 A 的人行道空间通过少 126,553 次，静态位置通过状态切换率从 10.39% 升至 11.11%。长间隔在运动或遮挡处可能失效，上方比例也不能证明局部形状准确。草坡与水面仍未恢复。空间质量 FAIL，独立验收 NOT_RUN。不能由这两段开发片推断其他场景效果。

## 正式接入复核

**工程一致性 PASS。** [逐帧核验回执](follow8.json)记录两段运行结果、比对范围及资源日志指纹。直接复用封存的相机、位姿与预测，没有重新采集、调用估深模型或训练。五项规则测试通过。两条路线逐帧检查第一项后的距离摘要和第二项后的实际距离数组，均与各自获批版本一致。最终 202 帧无损颜色、来源编号、帧龄、光轴深度和状态逐元素一致。上表沿用相同输出的既有评估。工程复核不构成新场景验证。

本机结果为 `runs/follow8_approved_straight/follow_8m.mp4`、`runs/follow8_approved_turn/follow_8m.mp4`，各 101 帧，832 × 480，10 Hz。抽查原图对照与正式无损帧。直行第 40 至 42 帧左侧红车经过时，车顶和车头仍有随时刻变化的缺口。右转第 79 至 81 帧桥两侧仍大面积缺失，右侧草坡呈断续条带。以上为局部目视记录，不能由黑色区域的外观单独判定缺失原因。
