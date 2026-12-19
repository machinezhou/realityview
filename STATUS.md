# 当前状态

**实验已停止，无待恢复任务。** 保留 [GCD Direct 六路 9000 步 A 组](reports/g3_diagnostic/review.md#9000-步基线复核与复现)作为比较基线。自车优先看是否存在、能否辨认为车及是否连续。近车漏失、转弯形变和跨窗跳变仍未解决。

[AnyView 诊断](reports/av_camera/review.md)结束。同源复制保留构图。CARLA 双路对照中，接入左前或左后视角均出现自车丢失。左后组未可靠恢复五个目标事件。未进入六路。[复盘索引](reports/av_camera/README.md)指向独立证据分支，开发继续使用 main。

**下一步为重大架构调整评审，尚无获批实现。** 等待用户给出新方案。此前自主执行时限已结束，不从历史命令恢复训练、推理、采集或结构调整。环境、权重缓存及本机依赖见[资源快照](reports/documentation/reorganization.md)。先读[专项索引](docs/design/README.md)、[长期规则](AGENTS.md)和[唯一资源配置](work/configs/resource_limits.json)。本地权重与缓存不随 Git 克隆分发。
