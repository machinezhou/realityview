# Codex交接：Generation-first

当前入口：根README → AGENTS.md → docs/design/generation_first/README.md、STATUS.md → reports/gcd/review.md。

2026-12-14按用户完整方案切换主线；旧代码与未提交OmniRe准备保存到远端backup `6f97c67`，原数据和P0环境保留。新主线已提交推送，不重建/强推分支。旧P3–P6和Demo/Teacher下一步均冻结。

2026-12-15完成GCD官方及AV2 RGB两段14帧推理，以及一个官方样本FP32权重精度对照。G1运行PASS；G2画质暂不验收。权重已完整下载并校验，不要重新下载、重新安装或重复执行同名目录。结果在runs/gcd_official_14、gcd_av2_14、gcd_official_fp32；轻量证据和两段工程里程碑已归档。

指定gradual模型在14帧中逐渐抬升，不等于全程固定Follow。输出细节失真不是仅由本次半精度参数造成；仍不能把全部问题归因于模型训练，尚无原作者栈逐位复现。下一步按失败证据决定有界实验，不能自动扩大到CARLA/训练或恢复几何Teacher。保持50GB、单次3600秒、最多两轮有依据降配、不动P0及外部环境约束。不要把未验收能力改成成功。

后续用户认可观感并要求继续加长，G2已开始准备direct固定视角模型。当前最新状态见STATUS和reports/gcd_direct；不得依据上段“只保留首轮结果”停止已授权的连续视频实验。新增下载不动旧权重，需先检查weight_manifest.complete再运行。长片入口run_gcd.py --variant direct --windows 6，配合AV2目录、stride 2及独立运行名，仍以bounded_run限制3600秒。

2026-12-15最新：direct权重complete=true且全部CRC通过，两个模型均保留，切勿重下。direct AV2短片及64帧均已完成，分别runs/gcd_direct_av2_14、runs/gcd_direct_av2_64。轻量证据reports/gcd_direct，精选视频milestones/g2。工程连续链路PASS；自车末段由深色变浅色，长期身份一致性FAIL。下一步先审查现有模型的跨窗口历史条件能力，再决定有界对照；共享噪声和后期融合已证明不足，不重复堆时长。项目约43.4GB，余量约6.6GB，不启动训练/CARLA。
