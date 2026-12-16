# 当前执行优先级（2026-12-15 G3）

2026-12-16最新：G3完成320组六路环视+Follow同步采集和600步端到端训练；工程链路PASS，独立场景泛化、时序质量FAIL，暂不扩量。详见 `reports/g3_carla/review.md`。 历史待执行描述不再生效，不重复下载/安装/训练。
用户已解除50GB阻碍，现行总项目300GB、单次模型实验3600秒。GCD优化冻结。正式执行CARLA六路同步环视RGB + Follow RGB，320组冒烟配对学习；禁止未来帧、显式几何/Teacher，独立场景验证与输入依赖测试。下文为保留历史，旧“不得安装/训练”“BLOCKED_BUDGET”不再生效。当前限制见AGENTS.md及work/configs/resource_limits.json。

# Codex交接：Generation-first

当前入口：根README → AGENTS.md → docs/design/generation_first/README.md、STATUS.md → reports/gcd/review.md。

2026-12-14按用户完整方案切换主线；旧代码与未提交OmniRe准备保存到远端backup `6f97c67`，原数据和P0环境保留。新主线已提交推送，不重建/强推分支。旧P3–P6和Demo/Teacher下一步均冻结。

2026-12-15完成GCD官方及AV2 RGB两段14帧推理，以及一个官方样本FP32权重精度对照。G1运行PASS；G2画质暂不验收。权重已完整下载并校验，不要重新下载、重新安装或重复执行同名目录。结果在runs/gcd_official_14、gcd_av2_14、gcd_official_fp32；轻量证据和两段工程里程碑已归档。

指定gradual模型在14帧中逐渐抬升，不等于全程固定Follow。输出细节失真不是仅由本次半精度参数造成；仍不能把全部问题归因于模型训练，尚无原作者栈逐位复现。下一步按失败证据决定有界实验，不能自动扩大到CARLA/训练或恢复几何Teacher。历史当时保持50GB（现行300GB）、单次3600秒、最多两轮有依据降配、不动P0及外部环境约束。不要把未验收能力改成成功。

后续用户认可观感并要求继续加长，G2已开始准备direct固定视角模型。当前最新状态见STATUS和reports/gcd_direct；不得依据上段“只保留首轮结果”停止已授权的连续视频实验。新增下载不动旧权重，需先检查weight_manifest.complete再运行。长片入口run_gcd.py --variant direct --windows 6，配合AV2目录、stride 2及独立运行名，仍以bounded_run限制3600秒。

2026-12-15最新：direct权重complete=true且全部CRC通过，两个模型均保留，切勿重下。direct AV2短片及64帧均已完成，分别runs/gcd_direct_av2_14、runs/gcd_direct_av2_64。轻量证据reports/gcd_direct，精选视频milestones/g2。工程连续链路PASS；自车末段由深色变浅色，长期身份一致性FAIL。下一步先审查现有模型的跨窗口历史条件能力，再决定有界对照；共享噪声和后期融合已证明不足，不重复堆时长。项目约43.4GB，余量约6.6GB，不启动训练/CARLA。

最新覆盖（G2.1，2026-12-15）：用户授权的一次历史条件实验已完成。runs/gcd_history_av2_64保留原始视频/各窗口latent，reports/gcd_history保存对照审查。64帧/seed1234/配置与G2相同，首窗口逐字节一致；后续4帧潜变量在25步EDM中钳制，未融合。约束只延后身份漂移，判FAIL并停止GCD优化，禁止自动重试调参。G3可行性已完成：CARLA官方安装约20GB，剩余额度约6.56GB，BLOCKED_BUDGET，未安装/训练；参考reports/g3_carla/feasibility.md。旧段落中的“下一步历史约束”已完成，不再重复执行。
