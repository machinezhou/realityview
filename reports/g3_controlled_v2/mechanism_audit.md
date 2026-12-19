# 相机条件与跨视图机制审查

本文件为审查证据，不是执行指令；当时方案见[G3专项](../../docs/archive/2026-12-19/generation_first/g3/README.md)。固定源码URL、commit和文件hash见[来源清单](sources/manifest.json)。未下载新模型或安装新环境。

- [MagicDrive官方实现](https://github.com/cure-lab/MagicDrive)：blocks.py在原Transformer后增加独立跨视图注意力，用零初始化connector连接；适合保留已有生成能力。但其原任务含多相机输出和几何条件，不能直接搬入单Follow输出GCD。这里采用标准注意力及零残差原则，省略其几何条件与生成骨干。
- [MVDream官方实现](https://github.com/bytedance/MVDream)：openaimodel.py使用相机输入的两层MLP嵌入；attention.py将多视图token联合注意力。该实现的num_frames表示视图，而GCD表示时间；直接替换会混淆轴含义，故不采用整套模块。

本轮将固定相机ID经MLP加入条件token，再通过标准PyTorch多头注意力汇入已有融合latent。帧独立作为batch、摄像头是key/value来源，原GCD视频时间注意力不变。输出线性层零初始化，初始必须严格等价于上一轮六路最佳模型。保留原融合和time-LoRA，新增条件侧小模块，不重新设计生成模型。

这是一项依据成熟机制的本地接口适配，不是复制完整MagicDrive/MVDream，也没有继承它们的预训练跨视图权重。相机ID适用于固定rig，不能宣称对未知外参泛化。池化token可能丢失细节，是资源可控的首轮验证限制。编码和注意力合为一个候选模块，本轮无法单独归因；推理置零/错序检查只提供依赖性证据。

空间LoRA可加在GCD VideoUNet已有空间transformer的投影层上，保留冻结基础权重，技术上可沿用当前PEFT机制。但本轮已经改变条件机制，故空间LoRA标为NOT_RUN，避免同时改变关键变量。没有资源/架构依据时，不新增另一生成模型。

预算比较按相同数据、训练步数、批次/窗口和随机数定义；新增模块的参数量和实测秒数另报，不声称FLOPs相等。单/三路沿用共同六路训练历史，因此结论限定为共同初始化后的摄像头可用性适配。
