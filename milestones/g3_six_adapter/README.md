# G3六路预训练适配：工程里程碑

视频展示固定Town03测试场景，依次为Follow真值、GCD Direct零样本、六路冒烟适配、六路扩量微调。工程链路成功与画质验收分开判断，结论及数据见[实验报告](../../reports/g3_six_adapter/review.md)。

[gcd-six-view-adaptation-test.mp4](gcd-six-view-adaptation-test.mp4)为64帧、10fps、6.4秒。各输出原样排列，仅添加标题；原生14帧窗口直接切换，没有历史约束或后期融合。这不是原生长视频一致性成果。未把GT作为模型推理条件。

输入和GT来自CARLA0.9.15，GCD Direct权重、适配器、原始输出及清单hash见报告。CARLA代码MIT、资源CC-BY；GCD代码GPL-3.0，预训练权重CC-BY-NC-SA-4.0，使用与再分发须遵守相应许可，不能把该衍生成果标成无条件商用。
