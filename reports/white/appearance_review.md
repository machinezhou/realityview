# 2.3 细节还原与视频扩散专项评审

[报告索引](../README.md) · [冻结权重实验](trace.md) · [当前架构](../../docs/design/network.md)

> 历史评审，非执行文档。本文按 `e97717e` 评审，后续对短程水平错位的部分核验见[细节追踪](trace.md#短程错位复核)。

本轮仅复核论文、公开源码和本地实验记录。外部方法未本地复现，扩散对照 NOT_RUN。没有同设定的证据能将模糊归因于未使用扩散。

## 从哪一步开始不确定

以 e97717e 的[生成器](../../white/generator.py)为准。640² 鱼眼先编码为 320² 特征。每路在 160×90 格点选深度与偏移，四个相邻细格点共享选择和偏移，各自重新投影。320×180 的细节经相机加权、单通道门控、1×1 注入与主干相加，最终经两级像素重排生成 1280×720。共享偏移可能跨越边界，特征通道也可能保存格内信息，单凭尺寸不能断定损失发生在哪一层。[训练损失](../../white/fit.py)已有绝对误差、梯度、局部和时序约束。

原实验以窗格为例，原图对应位置仍有强反差，生成后明显变淡。按坐标查原图没有经过编码器；特征差能区分边缘与平坦点，也不保证能读出边缘的方向、颜色和格内位置。因此细节支路有贡献、放大会增加假边已有因果证据，解码器是主要瓶颈尚无证据。2 像素只用于分组。

## 可借鉴的实证

- [IBRNet §4.3](https://openaccess.thecvf.com/content/CVPR2021/papers/Wang_IBRNet_Learning_Multi-View_Image-Based_Rendering_CVPR_2021_paper.pdf)与[实现](https://github.com/googleinterns/IBRNet/blob/41807b2bb7c598aaeec8c9e5eb144856aa6643bf/ibrnet/mlp_network.py#L230-L270)。沿射线的每个候选点预测跨相机权重，对原 RGB 加权。直接回归颜色略差。相邻视角共视条件更好，不能外推到当前四鱼眼盲区。
- [Omni-Scene](https://openaccess.thecvf.com/content/CVPR2025/papers/Wei_Omni-Scene_Omni-Gaussian_Representation_for_Ego-Centric_Sparse-View_Scene_Reconstruction_CVPR_2025_paper.pdf)与[实现](https://github.com/WU-CVGL/Omni-Scene/blob/e431ea97b4043376ebbd9e3e431a765a9fed2d0f/model/omni_gs.py#L170-L190)。像素分支补远景和细节，体积分支提供场景结构，两组高斯合并渲染。说明环视场景可以单独保留外观来源，未证明本项目需要高斯或另一套网络。
- [MVSplat360 表 3a](https://arxiv.org/pdf/2411.04924#page=9)与[实现](https://github.com/donydchen/mvsplat360/blob/986a9917e6ddb103f5c6370890d42da65bf89d9e/src/model/model_wrapper.py#L410-L420)。DL3DV-10K 的逐项对照如下。FID 描述整体分布，不能验证特定车辆或灯态。该方法用预训练视频扩散和多视角静态场景，不能据此预测本地从零训练的收益。

|配置|SSIM ↑|LPIPS ↓|FID ↓|
|---|---:|---:|---:|
|MVSplat|.433|.501|78.95|
|加视频扩散|.399|.556|38.05|
|再引入多视角注意力|.467|.451|22.78|
|再引入几何渲染特征|.514|.418|17.01|

- [StreetCrafter §6](https://openaccess.thecvf.com/content/CVPR2025/papers/Yan_StreetCrafter_Street_View_Synthesis_with_Controllable_Video_Diffusion_Models_CVPR_2025_paper.pdf)与[实现](https://github.com/zju3dv/street_crafter/blob/9937775ba12f069d363c61ad00ff977900660f9c/video_diffusion/sample_condition.py#L339-L355)。用激光雷达渲染作空间条件，采样函数默认 50 步，论文把实时渲染放在蒸馏之后。其几何输入、视频处理和算力条件不能直接套用。对本项目，未来帧和额外传感器不得用于推理。

## 建议的判别实验，未执行

先用冻结 S/M 和原五段，把同一条真值边缘周围的亮度剖面拆成位置误差、过渡宽度、两侧亮度差。按单帧先测再汇总，避免对移动或错位边缘直接平均。分别比较离线深度回投、原采样位置取 RGB、同一格点下简单插值重建、实际输出。用已知位移的特征图案校验测量方法。真值仅用于评估。训练场景和验证场景分开，独立测试继续封存。

若单帧边缘锐利但位置漂移，优先核查几何和时序。若简单插值已明显变软，优先量化格内采样和相位限制。若原图参照仍清晰而输出更软，下一轮可在固定特征上以等容量小读出器比较不同层能否恢复局部亮度差，单独审批训练。插值参照不代表网络特征的理论上限。

仅在可见纹理传递已验证、剩余问题集中在来源不足时，再讨论条件生成对照。固定因果输入、数据、计算预算，用同场景视频比较真值、基线和候选。分开报告可见区还原、不可见区观感、车辆增漏、灯态切换、遮挡后重现和闪烁。扩散需重复种子检查对象是否变化，记录延迟和显存。不能把补出的细节作为真实观测。
