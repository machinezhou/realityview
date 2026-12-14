# P0 运行记录：PASS

2026-12-14，Geometry Oracle 基线；不是 Camera-Only，也不是实时性能承诺。

## 配置与复现

上游 commit：80a0db0812f22ba6ab5bfdb43d74a93427f7ce4b。上游工作树未修改；本地 wrapper 仅将运行目录改为项目内。配置：work/configs/av2_light_5070ti.yaml，与 Light 原稿相比仅将 log/模型路径改为项目内并设置 max_ticks=40；repair 关闭。

```bash
source work/scripts/project_env.sh
export HF_HUB_OFFLINE=1
python work/scripts/bounded_run.py --name p0_render_repeat --seconds 3600 -- python work/scripts/run_p0.py --config work/configs/av2_light_5070ti.yaml --log_path data/av2/d5fa4d54-74ba-369c-a758-636441ad7f07 --headless --tour --name p0_av2_light_5070ti
```

以上重跑使用新目录名，避免覆盖原实验。依赖版本、模型 revision 和许可见 [环境报告](p0_environment.md)。虚拟相机轨迹为固定上游的 `--tour` 逻辑。

- 数据 log：d5fa4d54-74ba-369c-a758-636441ad7f07；起点 start_s=0；tick 索引 0–39；时间戳 315977165199927214 至 315977167149927212 ns。
- 输入：七路 RGB、标定、GT pose、LiDAR、3D boxes。首 tick 的五路相机尚无不晚于当前时间的帧，各记录一次 missing；未读取未来帧，40 ticks 无丢弃。
- 实验约 08:24:30–08:24:42（北京时间）；含模型加载的 wrapper 用时 12.22 秒。依赖下载、安装、预先扩展编译不计入本次时间，不能称为全新环境冷启动性能。
- 上游报告 achieved_rate_hz=4.65；视频播放帧率 20 fps，两者不同。
- 采样整卡显存峰值 8,117 MiB，包含桌面；每 2 秒采样一次，可能漏掉瞬时峰值，不是精确的进程峰值。初始整卡使用 1,029 MiB。
- 项目占用约 12.9GB，低于 50GB；实验低于 1 小时。
- 最终静态 Gaussian 1,278,349，动态 220,040。
- 核心渲染 960×540；含七路原图和状态信息的最终画布 1920×1080。
- H.264/NVENC MP4：40 帧、20 fps、2.00 秒；完整解码无报错。

## 产物与证据

- 原始视频：runs/20261214_082431_p0_av2_light_5070ti/demo.mp4。
- 已同步里程碑副本：[P0 Geometry Oracle 视频](../../milestones/p0/geometry-oracle-40ticks.mp4)，字节级一致；SHA-256 见 milestones/p0/README.md。
- 原始运行日志、配置、metrics 与 snapshots：同目录。
- 资源与进程记录：runs/p0_render_20261214/。
- 轻量归档：[metrics](p0_metrics.json)、[execution](p0_execution.json)、[resources](p0_resources.csv)、[视频探测](p0_video_probe.json)。
- [视觉检查](p0_visual_review.md)、[关键帧](p0_contact_sheet.jpg)。

40 ticks、完整解码、可辨第三人称、环境隔离及运行证据均满足 P0。P1 尚未执行；2 秒结果不能说明长时间稳定性。
