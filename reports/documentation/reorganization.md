# 文档重整记录

已将当前文档职责分为总体设计README、长期执行规则AGENTS、唯一根STATUS和树形专项设计。CODEX_HANDOFF的有效交接信息合并入状态/专项，不再维护副本。P0–P6、Teacher、旧Generation-first、自研CNN执行计划和原始Kickoff已移入docs/archive，均明确非执行；实验报告、原始失败数据及Git历史保留。

Kickoff提取：六路环视到第三人称Follow、结构与时序优先、离线可接受、预训练优先、隔离执行、如实记录验证与许可证。旧阶段命令和几何Teacher方案未迁入当前执行树。

设计原位替换、状态覆盖、禁止重复交接、归档不参与调度、资源配置唯一来源写入AGENTS。资源数值仅来自work/configs/resource_limits.json。旧报告数字保留为当时实测，不是现行限制。

路径迁移清单见archive_map.json；本项目Markdown本地链接和当前文档冲突检查见check.json，由work/scripts/check_docs.py重跑。历史文档只修改归档标识与链接相对路径，报告结论未重写。

CARLA下载/解包预算与G3运行包装器也改为读取唯一资源配置，避免文档统一后工具仍保留独立上限。
