> ARCHIVED — 历史证据，禁止作为当前执行指令。现行入口：[总体设计](../../../../../../README.md)。

# P0 状态与交接

- 阶段状态：PASS
- 已完成：独立环境、CUDA 实算与扩展编译、上游测试、单个 AV2 log、40 ticks 渲染和视频检查。
- 执行检查：17 tests passed / 2 skipped；40 ticks，MP4 40 帧完整解码，第三人称可辨。
- 审视报告：[环境可行性](../../../../../../reports/p0/environment_feasibility.md)。新增证据：[环境](../../../../../../reports/p0/p0_environment.md)、[运行](../../../../../../reports/p0/p0_run.md)、[视觉](../../../../../../reports/p0/p0_visual_review.md)。
- 技术阻塞：P0 阻塞已解决；画质问题留待 P1 评估。
- 下一步：以此配置进入 P1 的 5–10 秒连续视频评估；P1 尚未启动。

## 设计决策

- 2026-12-12：依据 kickoff 重建树形设计；历史技术信息不视为当前验证结果。
- 2026-12-12：澄清 P0 原稿歧义：资源限制仅作为阻塞证据，不自动算验收通过。

## 运行记录

- 上游 commit：80a0db0812f22ba6ab5bfdb43d74a93427f7ce4b。
- 原始主机检查：[host_environment.md](../../../../../../reports/p0/host_environment.md)。
- 独立 conda 环境与依赖已完成安装（2026-12-14）。日志：work/tmp/logs/conda-create-retry.log。
- 缓存隔离入口：work/scripts/project_env.sh；已禁用 conda 用户环境注册。
- 源码输入审计：[camera_only_handoff.md](camera_only_handoff.md)。

## 待决事项

P3 的 PASS 应表示评估完成而非画质满意；进入 P3 时细化。转向接口、输入审计和基线证据要求见本叶子 README。

P0 隔离环境准备及短视频验证已完成。

## 2026-12-14 恢复检查

- 上次任务于 2026-12-12 16:51:51（北京时间）因 `usage_limit_exceeded` 结束；会话没有正常收尾。这是会话中断的直接原因。
- 同时存在下载阻塞：首次 conda 下载连接失败，重试后环境创建成功；PyTorch 分片下载出现超时、部分文件及 SSL 错误；pip 的 cuDNN 下载多次断开，未完成安装。
- 当前独立环境中 torch、torchvision、numpy、av2、transformers 均未安装；未发现相关下载或实验进程仍在运行。data/ 与 runs/ 仅有占位文件。
- 尚未执行 CUDA 实算、上游测试、数据下载或渲染，不能判断运行兼容性与画质。
- 原有未提交文档、配置和脚本仍保留。恢复入口为依赖下载与安装，不必重建设计或重新克隆上游。
- 下载错误证据：work/tmp/logs/torch-parallel.log、torch-part0.log、pip-dependencies.log。

## 2026-12-14 执行结果

- 恢复网络下载，补齐 CCCL 头文件及项目内 libcudart 链接；GPU 与 CUDA 扩展通过。
- 2398 个数据文件与远端大小清单一致，固定模型版本并保存 SHA-256。
- 运行目录：runs/20261214_082431_p0_av2_light_5070ti/；40 ticks，2 秒，视频完整解码。
- 用时 12.22 秒；2 秒采样整卡显存峰值 8117 MiB，含桌面且可能漏掉瞬时峰值。
- 初始空场景、远处空洞、漂浮碎片和路面重影仍存在；本次仅通过 P0。
- 本节为最新状态，上方“恢复检查”保留的是开始执行前的历史快照。
