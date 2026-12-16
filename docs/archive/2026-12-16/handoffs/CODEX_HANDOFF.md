> ARCHIVED — 历史证据，禁止作为当前执行指令。现行入口：[总体设计](../../../../README.md)。

# RealityView当前交接（2026-12-16）

先读README、AGENTS、docs/design/generation_first/G3_PRETRAINED.md及STATUS。用户最新决策优先：预训练模型优先，冻结从零CNN；使用现有GCD Direct权重与已有320组CARLA六路+Follow数据，单路零样本→可行时参数高效微调及对照→评估六路适配。

当前离线实验允许原生完整14帧窗口，不实施实时因果约束。Follow GT只作监督和评估，不能成为推理输入。完整窗口输出保存，无后期融合；原生14帧不冒充长期一致性。不要重启已停止的因果末帧任务runs/g3_gcd_direct_zero，保留其部分产物和中断记录。

新执行脚本work/scripts/g3_gcd_*.py，结果runs/g3_gcd_offline_*，轻量证据reports/g3_gcd_pretrained。现有模型、CARLA数据、独立g3_train环境均已就绪，不重下权重、不重采数据。每次重入先核对进程与execution.json，避免重复训练或并行争抢GPU。

300GB项目预算、3600秒/模型实验、最多两次有依据资源降配。所有写入和缓存限项目，不改P0、系统及其他项目；Git正常提交推送，不强推、不删除历史。遇阻报告资源或架构证据，不转从零CNN。

历史证据：reports/gcd、gcd_direct、gcd_history、g3_carla；旧几何/OmniRe/DGGT/Teacher仍冻结，backup远端6f97c67保留。

2026-12-16执行结论：原生离线零样本基线、单路60步LoRA及效果对照已完成。工程PASS，独立测试MAE仅改善0.64%、时序未改善，画质未达标；六路适配已评估但未实施。结果见 `reports/g3_gcd_pretrained/review.md`。不重复运行已完成任务。
