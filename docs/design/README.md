# 专项设计索引

上级：[总体设计](../../README.md)。执行现状只见[根STATUS](../../STATUS.md)。

当前设计树：[生成优先路线](generation_first/README.md) → [G3 六路条件适配](generation_first/g3/README.md)、[AnyView 独立评估](generation_first/anyview/README.md)。

各叶子描述当前数据接口、方法、实验顺序与验收边界，不保存历史调度。冻结专题在[归档索引](../archive/README.md)中查阅，不属于当前执行树。

## 历史证据导航（不授予执行权限）

- [P1 几何基线](../../reports/p1/gate_review.md)完成 10 秒工程演示，[P2](../../reports/p2/multiscene.md)在三个场景复核跟随和环绕。使用 AV2 相机、LiDAR、真值位姿与框，规则填洞和车辆模板不能恢复未观测表面。天空接缝、道路拉伸和破碎车辆仍存在，未验证纯视觉重建或 Teacher 质量。
- [GCD 原版](../../reports/gcd/review.md)跑通短窗，[Direct](../../reports/gcd_direct/review.md)能固定跟随构图，多窗身份不稳。[历史潜变量投影](../../reports/gcd_history/review.md)未通过长期一致性门槛。[从零 CNN](../../reports/g3_carla/review.md)独立场景泛化失败。
- [单路微调](../../reports/g3_gcd_pretrained/review.md)改善有限。[六路 1200 步](../../reports/g3_six_adapter/review.md)改善轮廓和画面误差，周车与时序仍差。[路数及注意力对照](../../reports/g3_controlled_v2/review.md)、[低学习率](../../reports/g3_low_lr/review.md)、[空间 LoRA](../../reports/g3_spatial/review.md)没有稳定增益。[接口审查](../../reports/g3_condition_audit/review.md)修正编码随机性和分块差异。
- [受控扩量](../../reports/g3_growth/review.md)未达标。[180 段](../../reports/g3_scale/review.md)证实部分额外视角贡献。[选优与镜序](../../reports/g3_selection/review.md)显示 7200 步画面较好，切口改善不能保证运动与车辆真实。[时序损失](../../reports/g3_selection/temporal/review.md)未超过原生损失 A。[五倍数据](../../reports/g3_five/review.md)将 180 与 900 段两组从 9000 续至 18000 步，均在 13500 步已见时序退化，不能推断数据扩充必然无效。[9000 步复现与分路诊断](../../reports/g3_diagnostic/review.md)记录保留依据。
- [AnyView 原版与 LoRA](../../reports/av32/review.md)使用 32 段训练 500 步。250 步全图及边缘改善，周车未稳定获益，时序误差上升。[冻结多视角对照](../../reports/av_camera/review.md)确认方向条件有效，但静止时会生成多余车辆。复制前视未复现异机位构图崩溃，尚未分离内容、射线及注意力交互的影响。
