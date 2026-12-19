# 文档重整记录

已将当前文档职责分为总体设计README、长期执行规则AGENTS、唯一根STATUS和树形专项设计。CODEX_HANDOFF的有效交接信息合并入状态/专项，不再维护副本。P0–P6、Teacher、旧Generation-first、自研CNN执行计划和原始Kickoff已移入docs/archive，均明确非执行；实验报告、原始失败数据及Git历史保留。

Kickoff提取：六路环视到第三人称Follow、结构与时序优先、离线可接受、预训练优先、隔离执行、如实记录验证与许可证。旧阶段命令和几何Teacher方案未迁入当前执行树。

设计原位替换、状态覆盖、禁止重复交接、归档不参与调度、资源配置唯一来源写入AGENTS。资源数值仅来自work/configs/resource_limits.json。旧报告数字保留为当时实测，不是现行限制。

路径迁移清单见archive_map.json；本项目Markdown本地链接和当前文档冲突检查见check.json，由work/scripts/check_docs.py重跑。历史文档只修改归档标识与链接相对路径，报告结论未重写。

CARLA下载/解包预算与G3运行包装器也改为读取唯一资源配置，避免文档统一后工具仍保留独立上限。

## 2026-12-19 本机资源核对

仅作环境快照。Git 保存实现、配置、证据索引及哈希，完整复现依赖本机未跟踪的环境、上游源码、权重和缓存。项目脚本以 /home/lawson/projects/realityview 为根。Ubuntu 24.04.4 LTS，RTX 5070 Ti（16303 MiB），驱动 595.112.07，系统内存约 46 GiB。项目实际占用约 272 GB，物理磁盘余量约 1.2 TiB，执行前仍须读取[资源配置](../../work/configs/resource_limits.json)。

|项目内 .conda/envs 子目录|运行时与用途|
|---|---|
|realityview|冻结 P0，Python 3.12.16，Torch 2.11.0+cu130，深度缓存 data/models/depth-anything-v2-small|
|g3_carla|Python 3.10.22，CARLA 0.9.15，模拟器在 upstream/carla-0.9.15|
|gcd、g3_train|Python 3.12.16，Torch 2.11.0+cu130，分别对应原版与 G3。基线使用 [g3_env.sh](../../work/scripts/g3_env.sh)|
|anyview|Python 3.12.16，Torch 2.7.1+cu128，独立 [anyview_env.sh](../../work/scripts/anyview_env.sh)|

- upstream/gcd 固定 761569f3d25f9abff448729d85c94ec710f18df2，已应用 [LPIPS 离线补丁](../../work/patches/gcd-no-redundant-loss-download.patch)和[窗口噪声补丁](../../work/patches/gcd-explicit-window-noise.patch)。data/models/gcd 下使用完整 state.pt，旧 .part 文件不作权重。参见[基线复现](../g3_diagnostic/review.md#9000-步基线复核与复现)。
- upstream/AnyView-DVS 固定 11b7189e81087017265a72777a409896ea9f4098。已按[权重清单](../av32/train.json)验证 checkpoints 内模型、分词器和默认文本嵌入，以及 runs/av32 下 100、250、500 步适配器。沿用各报告的研究许可范围。
- data/carla/g3_scale 保存原 180 段训练池及独立验证、测试，g3_five 保存新增训练数据。data/carla/encoded_gcd_six 下按 manifest 哈希前 16 位分目录，已核对[原池 200 个缓存](../g3_scale/cache_seal.json)与[新增 720 个缓存](../g3_five/cache.json)。原池含 20 个验证缓存，严禁混入训练。复盘分支只作证据，入口见[视频索引](../av_camera/README.md)。
