# 当前状态

[G3 低学习率续训](docs/design/generation_first/g3/README.md)已完成。工程 PASS，质量提升 FAIL。1800 步后验证仍选第 0 步，保留 runs/g3_six_expanded/adapter.pt。原 1280 组数据不变，无运行中任务。[报告与画面对照](reports/g3_low_lr/review.md)

下一步先审查现有训练缓存与推理条件的一致性，核对各相机特征、噪声及窗口索引，确认额外视图收益不稳定是否与接口有关。暂停继续调整学习率。
