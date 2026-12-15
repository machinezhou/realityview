# 新主线状态（2026-12-15）

- G0：PASS。旧主线及未提交准备保存至远端backup `6f97c67`；main正常提交演进，保留全部历史。
- G1：PASS（工程链路）。官方ParallelDomain样本和AV2 RGB零样本均完成14帧、384×256、25步推理；完整进程各约20.4秒，FP16峰值张量显存9.819GB，无OOM或资源降配重试。
- G2：固定Follow和64帧/6.4秒工程链路PASS，direct短片20.37秒、连续窗口62.94秒完成。长期身份一致性FAIL：自车外观和颜色漂移；融合仅减轻接缝，仍有重影。真实空间忠实度NOT_VERIFIED。见reports/gcd_direct/review.md。
- 精度对照：同种子FP32参数+FP16 autocast通过，20.42秒，峰值张量显存14.719GB；与FP16视频平均像素差0.736/255，明显伪影仍存在，不支持“主要由权重半精度造成”的解释。不是全FP32算术对照，也不是GT指标。
- G2.1：一次历史潜变量约束实验完成，机制/受控运行PASS、长期一致性门槛FAIL。接缝改善但变化移到未约束新帧，自车约5.5秒仍变浅。停止GCD优化，见reports/gcd_history/review.md。
- G3：可行性评估完成；官方CARLA安装约20GB，项目剩约6.56GB，BLOCKED_BUDGET。未下载/安装/采集/训练。最小方案及资源依据见reports/g3_carla/feasibility.md。G4–G6仍NOT_STARTED。
- 资源：当前约43.4GB/50GB；新增direct下载/转换1882.47秒，所有storage CRC通过，最终SHA256已记录。64帧峰值张量显存9.896GB；所有模型运行远低于3600秒。
- 已归档：reports/gcd/review.md、配置/来源/hash/资源/精度对照；milestones/g1保存两段1.4秒输入输出对照，代表运行链路成功，非画质成功。
- 冻结：旧Geometry Oracle、OmniRe/DGGT及Teacher路线。P0关键文件哈希不变，无遗留模型任务运行。

- 新里程碑：milestones/g2包含6.4秒原始切换和融合对照，代表固定视角连续链路成功。历史约束对照已完成且未达到长期一致性门槛；GCD优化停止，训练/CARLA未启动。

- G2.1资源：62.98秒，峰值张量9.897GB，项目约43.44GB；P0关键哈希复核一致。失败原视频保留本地，不上传为成功里程碑。
