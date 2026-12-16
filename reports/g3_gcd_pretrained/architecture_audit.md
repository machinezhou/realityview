# GCD Direct 官方训练与微调审查

依据本地固定官方源码commit761569f3d25f9abff448729d85c94ec710f18df2，文件哈希见source_manifest.json。官方入口：https://github.com/basilevh/gcd/tree/761569f3d25f9abff448729d85c94ec710f18df2 。未下载新骨干，未更改上游文件。

- `sgm/models/diffusion.py:128–170`原生提供everything、time、time_lora、dummy。time_lora冻结U-Net后，对名称含time的Linear插入PEFT rank16适配器。它并非专门为CARLA设计，支持机制不代表效果必然成功。
- 模型先加载权重再插LoRA。本项目现有权重为严格匹配Direct模型的转换state_dict；先严格加载，再按相同官方选择规则插入适配器，冻结其余参数。避免重新下载SVD或者随机初始化U-Net。
- `configs/train_pardom_rgb.yaml`与`StandardDiffusionLoss`：Follow目标经冻结VAE编码，加入同一片段一致的EDM噪声等级，条件来自输入RGB的CLIP特征和VAE latent；通过denoiser训练。使用官方Adam优化器，短程LoRA学习率1e-4，仅优化适配器；其余固定配置见脚本，不宣称逐位复现官方训练。
- 官方ParallelDomain加载器使用点云在线合成输入/目标，属于其数据来源流程，不是GCD推理的必要输入。CARLA已直接提供同步RGB配对，可替换加载器而保留网络和扩散目标，无需点云、Teacher或显式几何。
- `video_attention.py:114–137`跨时间无因果mask，VideoUNet与VideoDecoder也有时间卷积。用户最新授权离线完整窗口，因此直接复用原生双向时序机制，不实施因果修改；训练使用完整窗口损失。GT仅用于训练监督，采样不传GT。
- 官方输入通道8=4噪声latent+4条件latent；六路不是现成支持。未来适配应保留预训练骨干并审查条件融合方案，当前不实施六路、不把摄像头轴当时间轴。

## 本机策略与限制

RTX5070Ti实测16303MiB，桌面初始占用约1223MiB。先用既有FP16参数、官方SDPA和梯度检查点，LoRA参数保持FP32；在冻结编码器上预计算少量历史窗口条件及GT latent，编码器移回CPU，更新仅用GPU上的U-Net。预计算不是额外模型或蒸馏。分割不变：训练3个Town01场景，验证Town02；测试Town03不用于训练/选择。

首轮rank16，batch1片段、14帧384×256，60步上限，seed1234；训练窗口末帧13、27、41、55、63（完整14帧监督）。首次实际步骤必须有有限非零梯度、适配器变化、冻结参数版本不变。每20步用验证损失选择适配器，然后以与零样本完全相同的全部320帧离线输出做图像对照。验证全窗口去噪损失只是选择规则，不代替画质判断。

全参数训练不是本次默认路径：仅优化器状态、梯度和FP32权重便可能超出16GB，还未计算激活。LoRA减少可训练参数和优化器状态，但并不自动消除激活开销。是否可行以实际步骤和资源日志为准，不能从约10GB推理显存直接推断训练可行。最多两次有依据的资源降配；遇阻如实记录，不转从零CNN。

已有G3从零CNN证据见../g3_carla/review.md，保留不覆盖。历史GCD窗口投影失败仍有效，本试验没有恢复那条优化线。

PEFT兼容审查：隔离环境已装0.22.0，其Linear第三参数已从rank变为LoraConfig，官方旧位置参数调用不能直接运行。使用显式LoraConfig、r=16、alpha=1、dropout=0接入同一time层选择；这是API适配，不是新骨干。

显存优化保留：冻结编码器预计算20个窗口（15训练、5验证），缓存一次0.02条件增强；更新阶段对图像条件应用官方形式的逐帧10%条件丢弃。缓存条件增强不每步重采样，与完整官方数据增强流程有此差异。训练目标latent转FP32，FP16自动混合精度、初始loss scale128；时间结构与扩散目标保持原生。

实际首轮验证选点限制：GPU噪声固定，但官方sigma采样在CPU，首轮未固定验证CPU RNG，因此step20来自带噪声的验证比较，不能用曲线声称收敛改善。已为后续修正CPU/GPU RNG保存恢复；本轮不重训、不改选点。实际执行脚本和解释见executed_finetune_v1.py、validation_note.json。最终图像对照逐窗口重置CPU/GPU seed，不受此验证选点噪声影响。
