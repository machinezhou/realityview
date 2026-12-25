# 当前状态

[项目首页](README.md) · [设计总目录](docs/design/README.md) · [实验报告](reports/README.md) · [长期规则](AGENTS.md)

**阶段 2.3 万帧 S/M 容量对照完成，等待用户审核。** [结果与视频说明](reports/white/m23.md)。工程通过，跨地图画质未通过。两版第 15 轮最佳，M 改善部分车辆细节，背景、车色与灯态仍有缺陷。

- 先看 runs/m23train/review/common.mp4 与 new.mp4。两版权重分别在 runs/s23train/ 和 runs/m23train/，保留 best15.pt、末轮与全部配对缓存。清单 runs/s23/coverage.json。
- [三组冻结权重诊断](reports/white/trace.md)完成，视频在 runs/trace_review/。背景取样有偏差，取对后细节在注入、叠加及解码中仍变弱。[扩散专项评审](reports/white/appearance_review.md)提出的局部水平错位检查已完成，不能解释全部模糊。Town02 同预算 1280 过拟合对照已完成，整段边缘响应 29.25% → 29.37%，未见明显突破。视频 runs/res_train01/matched.mp4 待审核。建议先分开核验候选覆盖与选中率。L、五万帧未启动。Town10HD 保持封存。
- CARLA 阶段验收后按[实车迁移设计](docs/design/sim2real.md)从 ParkOcc 最小包核验开始。目前仅核对公开说明，实包、直接迁移与适配均未运行。
