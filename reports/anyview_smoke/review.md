# AnyView 单前视 LoRA 工程验证

工程 PASS，独立画质 NOT_RUN。使用 [TRI-ML AnyView-DVS 固定版本](https://github.com/TRI-ML/AnyView-DVS/tree/11b7189e81087017265a72777a409896ea9f4098) 的非商业研究权重，遵守该版本 LICENSE 和 NVIDIA Open Model License。沿用独立环境 Python 3.12、PyTorch 2.7.1+cu128。见[脚本](../../work/scripts/anyview_smoke.py)、[结果及哈希](result.json)、[执行记录](execution.json)。

从[冻结清单](../g3_five/freeze.json)选首个直行和转弯训练场景，各取前 41 帧，按时间戳检查 10 fps 并核验 RGB 与轨迹哈希。使用自车 XYZ 与偏航，未记录的俯仰和横滚设为零。固定安装外参按 CARLA 左手系转换，按目标首帧归一，驾驶尺度 1/16。前视输入，Follow 仅作监督。使用官方 prepare_batch 与 training_loss，576×384，缓存两组 latent。无实车、验证集或测试集参与。

冻结 BF16 骨干，仅末两个联合自注意力块的 Q/V 使用秩 4、倍率 1 的 FP32 LoRA。AdamW，学习率 0.0001，betas 0.9/0.99，权重衰减 0.1，batch 1，两段交替更新四次。共 65,536 个可训练参数。总用时 53.46 秒，缓存后约 2.67 秒/步。整卡每两秒采样峰值 10,004 MiB，包含桌面。PyTorch 分配峰值 7.95 GiB。

所有更新梯度有限且总范数非零。冻结权重无梯度。首段固定噪声损失从 0.10278744 变为 0.10278440，重置参数验证基线并从磁盘重载后复现更新值。仅做同进程权重重载，未验证优化器续训。不能用此微小变化推断生成质量、泛化或更大微调范围的可行性。适配器仅留本地 runs/av_lora_smoke/adapter.pt。
