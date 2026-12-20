# DriveRender 公开实现核查

按 2026-12-19 可取得的 [GitHub 源码版本](https://github.com/XUjiayi777/DriveRender/tree/1179cbdd0229e3dc89946d66f1fa25508086a627)、[论文 v3 含补充材料](https://arxiv.org/pdf/2611.40556v3)、[权重目录](https://huggingface.co/jxugl777/DriveRender/tree/2bf753832547b2f66eebcdae7bf3099f6dc4fbe8)核对。论文题目使用 Autoregressive，仓库标题为 Few-Step。版本按提交和内容指纹固定。下述源码路径相对于该提交。官方将 RealityView 标为早期预览。

## 论文与公开物的差别

- 论文 §3、附录 B–C 给出的训练过程含预训练 Wan2.1、联合文本和几何引导蒸馏、逐次减半采样步数、连续分段的双向教师分布匹配。训练几何使用过 LiDAR 对齐、双重投影及跨相机监督。论文中的两张参考图、三帧历史 latent 和五帧目标 latent 描述训练或一般框架。预计算 RealityView 实际没有源参考图。
- 论文表 2 是 H20、121 帧、排除 VAE 编解码的比较。主表以 Waymo 横移为主。长序列比较含内部数据与 14B。附录的合成配对、nuScenes 及消融同样无法验证本机四鱼眼、大高度外推或车辆真实性。表 5 还显示部分时间指标改善时空间指标会回落。
- 公开有推理、数据集转换、离线投影、流式入口及测试。未发现可执行的完整训练、蒸馏或大规模训练对生成流水线，无法从本次发布复现训练。权重目录实际有 14B 的 1、2、4 步和 1.3B 的 2 步。配置表还列 1.3B 四步，仓库预览也有该比较，但在核对的权重版本未见对应文件。
- 1.3B 使用 Euler 两步，非 14B 的 DMD 采样器。DiT 宽 1536、30 层、12 头、16 通道 latent，时空 patch 为 1×2×2。调度时间由 1 和 5/6 乘 1000 得到。单独对文件名、模型宽度、完整权重及条件通道做校验。见 [配置](https://github.com/XUjiayi777/DriveRender/blob/1179cbdd0229e3dc89946d66f1fa25508086a627/driverender/configs/models.json)、[加载器](https://github.com/XUjiayi777/DriveRender/blob/1179cbdd0229e3dc89946d66f1fa25508086a627/driverender/loading.py)。

## 三条调用路径

|入口|上游观测与几何|时序及缺口|
|---|---|---|
|realityview.inference + examples.yaml|现成 frames_pc、alpha、dynamic、目标 C2W 和 fx/fy/cx/cy，固定文本。验尺寸、连续编号、有限齐次位姿及位姿锚点。161 为既定环绕|只测生成。不能从产物倒推出前端到底用了哪些校正，也不能通过追加 Follow 参数切换轨迹|
|realityview.prepare|按数据集转换和位姿加载，Pi3X 窗口深度，GMOS-S 掩膜，可选测距校正、曝光增益、去偏色和离群过滤，自车网格深度合成|AV2 YAML 配置为 24 帧窗、12 帧重叠，深度受同窗后续观测影响。投影按当前与前 10 帧补大洞，即使配置 causal 也不是整链实时因果|
|realityview.streaming|生产者按独立时刻联合多镜头 Pi3X，CPU 投影，另一进程生成。可同卡或双卡，已有投影可跳过重建|入口强制关闭 coverage_warping，历史几何为零。场景运动掩膜全假，合成的可见自车进入运动掩膜。未运行离线 GMOS-S。不能将离线的动态分割和历史补洞性能归到流式入口|

关键证据见 [预处理](https://github.com/XUjiayi777/DriveRender/blob/1179cbdd0229e3dc89946d66f1fa25508086a627/realityview/prepare.py)、[流式开关](https://github.com/XUjiayi777/DriveRender/blob/1179cbdd0229e3dc89946d66f1fa25508086a627/realityview/streaming/__main__.py)、[逐时刻重建](https://github.com/XUjiayi777/DriveRender/blob/1179cbdd0229e3dc89946d66f1fa25508086a627/realityview/streaming/reconstruction.py)。

## 几何、动态和可见性

1. [相机入口](https://github.com/XUjiayi777/DriveRender/blob/1179cbdd0229e3dc89946d66f1fa25508086a627/realityview/preprocessing/cameras.py)按数据集决定相机数量。AV2 七路，nuScenes、PandaSet 各六路。图像经针孔去畸变、缩放和居中取景到 832×480，另有后视车身遮罩。需要曝光位姿、内参、外参及同步依据。相机轴为右下前。Follow 默认位置距后 7.6 米、地面以上 6.1 米、俯角 27°、焦距 488 px，和项目机位不同。
2. [Pi3X](https://github.com/XUjiayi777/DriveRender/blob/1179cbdd0229e3dc89946d66f1fa25508086a627/realityview/preprocessing/pi3x.py)使用 504×294、像素中心半像素补偿、已知内参和位姿先验。取局部点的 z 与 sigmoid 置信度。用已知与预测相机中心间较长基线的距离比中位数恢复米制尺度。无有效基线无法可靠定标。离线窗之间按置信度和距窗边距离混合，AV2 默认置信门槛 0.1。
3. 离线 [GMOS-S](https://github.com/XUjiayi777/DriveRender/blob/1179cbdd0229e3dc89946d66f1fa25508086a627/realityview/preprocessing/gmos.py)调用外部仓库，以相机序列和 Pi3、SAM 2.1、提议器权重生成二值运动标签。重映射后用于排除测距拟合中的运动邻域、禁止跨帧搬运动态点以及运动条件。没有持久车辆身份或运动补偿轨迹保证。
4. [测距校正](https://github.com/XUjiayi777/DriveRender/blob/1179cbdd0229e3dc89946d66f1fa25508086a627/realityview/preprocessing/alignment.py)剔除车身、逆深度边缘和运动邻域，投影近点，取 2–75 米锚点，按每路中位尺度和同表面近邻做正则化局部逆深度拟合，证据弱时退回全局尺度。有效静态像素存在但没有锚点时可抛错。关闭校正只跳过测距拟合。[AV2 适配器](https://github.com/XUjiayi777/DriveRender/blob/1179cbdd0229e3dc89946d66f1fa25508086a627/realityview/preprocessing/datasets/argoverse2.py)仍枚举扫帧文件名作为时钟，读取数据集位姿、匹配七路曝光并检查转换位姿。不能直接交给无 LiDAR 文件的车辆视频运行。
5. [渲染器](https://github.com/XUjiayi777/DriveRender/blob/1179cbdd0229e3dc89946d66f1fa25508086a627/realityview/render.py)由 K 逆、z 和 C2W 反投影，投到目标相机。多路共享最近深度缓冲，四邻双线性分片在深度容差内融合，近点优先。默认大洞用形态学开运算和连通面积筛选，近时刻静态点先占空像素，历史不覆盖已观测颜色。车模与场景做深度测试及接触阴影后进入条件。alpha 表明有投影或可见网格，不保证点位正确。生成端输出整幅 RGB，没有可靠区像素硬锁。

## 生成状态与工程含义

[rollout.py](https://github.com/XUjiayi777/DriveRender/blob/1179cbdd0229e3dc89946d66f1fa25508086a627/driverender/rollout.py)使用分窗自回归。第一窗由种子噪声建立历史，后续复用上一窗末三帧 latent。VAE 编码投影和解码生成结果分别保留因果缓存。首窗 17 帧，之后每整窗 20 帧。无源参考图的 Euler 尾窗重复末帧填充，解码时裁回真实长度。159 帧含 9 次窗口、18 次去噪调用，最后仅两帧是真实请求。切点须包括帧 17、37、57、77、97、117、137、157。

投影掩膜按四时刻与 8×8 空间块打包。相机 token 使用首帧相对坐标的目标 Plücker 射线，历史射线填零。每个块把相机编码注入自注意力，文本经交叉注意力进入。RealityView 中几何和目标流共享目标射线。缓存的固定文本、几何 latent、磁盘投影窗口与生成历史是不同机制。缓存替换输入应另用目录并复核来源。

原生鱼眼接入难度集中在上游。需新增四镜头时序、单位射线、有效区域、光轴深度到距离的换算、曝光和视觉里程计。普通针孔模型的多切面只适合作为可核对的桥接方案。若能先生成完整目标投影，可以保持修复器输入不变。若要把原始鱼眼特征直接送入参考流，需另做射线编码和跨视图验证。

## 发布与使用范围

[原代码](https://github.com/XUjiayi777/DriveRender/blob/1179cbdd0229e3dc89946d66f1fa25508086a627/LICENSE)为 Apache-2.0。[第三方说明](https://github.com/XUjiayi777/DriveRender/blob/1179cbdd0229e3dc89946d66f1fa25508086a627/THIRD_PARTY_NOTICES.md)将模型与数据条款分开。DriveRender 权重快照未见独立许可文本或明确授权标签，仅作本机研究，不发布权重或承诺商用。[Wan2.1](https://huggingface.co/Wan-AI/Wan2.1-T2V-1.3B)标注 Apache-2.0。[Pi3 代码](https://github.com/yyfz/Pi3/blob/a65e87ee9fb84ee4fd7a15ff8d8a26d16119da99/LICENSE)与 [Pi3X 权重 CC BY-NC 4.0](https://huggingface.co/yyfz233/Pi3X)分别核对。[GMOS](https://github.com/Jyxarthur/gmos)代码 Apache-2.0，外部组件权重需逐件核验。[AV2](https://www.argoverse.org/av2.html)沿用研究数据条件。[Executive Sedan](https://vinish.dev/free-3d-models/realistic-cars)由 vinish.dev 提供，CC BY 4.0，官方示例采用黑色简化着色与深度合成。

**2026-12-20 商用复核。** [上游许可说明](https://github.com/XUjiayi777/DriveRender#-license)明确分开源码和权重。核对 [1.3B 两步模型所属版本](https://huggingface.co/jxugl777/DriveRender/tree/2bf753832547b2f66eebcdae7bf3099f6dc4fbe8)的文件列表和模型卡元数据，未见明确商用许可。Pi3X 权重标明非商业用途，[许可定义](https://creativecommons.org/licenses/by-nc/4.0/)涉及主要目的是否为取得商业利益或金钱报酬，不能仅凭内部运行或不收费判定。GMOS-S 推理还调用 Pi3，仓内[该组件许可](https://github.com/Jyxarthur/gmos/blob/main/core/Pi3/LICENSE)含非商业用途字样，需澄清与后续条款的关系，并核实 GMOS-S 权重。面向商业产品的研发、微调、推理和车端分发应分别确认权利或更换组件。微调本身不能补齐授权。

## 本机复核

工程 PASS，画质验收 FAIL，产品四路 NOT_RUN。单一公开预计算场景 161，832×480、10 fps、159 帧、15.9 秒。按固定配置先执行官方干跑，再缓存相同提示词的 BF16 UMT5 输出并释放编码器，进入官方 `realityview.inference`。不改源码、参数或噪声策略。采用 SDPA、原版 Wan VAE、种子 0，停用编译、两类 CUDA Graph 和融合 RoPE。独立环境 Torch 2.11.0+cu130，和上游测试的 2.10 / cu128 不同。冷启动实测 57.44 秒，含导入、干跑、文本编码、权重加载、生成及编码。生成调用段约 49.83 秒。另制对照和解码校验 7.43 秒。两秒整卡采样最大 9994 MiB，未采到短暂文本峰值。Torch 文本阶段峰值分配 11627249664 字节，生成阶段 7868107776 字节。不能把整卡采样最大值当作绝对峰值。

从本地 `runs/dr_161/` 对照 projection.mp4、argoverse2_161/generated.mp4 和 comparison.mp4。原 PNG 与打包掩膜在 `upstream/driverender_161/realityview/examples/argoverse2/161/`。三份视频各 159 帧，逐帧 PTS 对齐。alpha 平均 76.15%，最低 63.42%（帧 145），包含可见车模，不等于真实纹理可信率。

- 直接审看帧 0、10、26 及每个切点前一帧、当帧、后一帧，另看 145 和 155。帧 0 天空、树梢和立面空缺被连续填上，升高后保留了路面补丁、斑马线和自车的大体位置。约 1.7 秒出现边缘发软。36–38 帧回看原尺寸，帧 37 投影中斑马线、双黄线较直，生成侧波动、涂抹，车轮和路边立面也变形。56–58 帧侧视路边纹理拖开。
- 76–78、96–98、116–118、136–138 帧恢复跟车方向后，路面字样、右侧白色车辆和前车关系较清楚。155–158 帧左侧小目标在原投影中孤立，生成时连出长条深色形体。由此不能认定遮挡内容或交通参与者身份正确。切点恰逢视角变化，不能仅凭这些帧归因于生成历史。
- 投影对纹理和构图有明显对应。示例只证明该输入可生成长于单窗的视频，无法验证视觉深度、GMOS-S、四鱼眼覆盖、LiDAR 开关、定位或项目 Follow 质量。先通过同轨小样分离几何质量和修复改写。

## 测量口径与重建环境

用[支持区分析](../../work/scripts/dr_consistency.py)对原始 PNG、alpha、dynamic 和生成视频做同像素对照。5×5 全有效且未标运动的区域平均占 51.65%，生成与投影平均绝对色差 13.19/255。相邻两帧共同支持上，色差残差的绝对变化在八个切点均值 12.18，其余帧对 11.56。未补偿光流，掩膜会遗漏运动。不能拿这个差值判定无跳变或证明真实还原。

- 公开提交通过 Git 树及 Blob 校验，含代码、测试、配置、许可和 161 的 281 个文件。核查论文正文及附录、模型和相机、预处理、轨迹、可见性、分窗、流式与权重加载路径。其余示例媒体、宣传素材和 14B 权重未下载。未对所有数据转换器或每一种硬件后端做动态测试。
- [源码获取](../../work/scripts/dr_source.py)、[Pi3X 源码](../../work/scripts/pi3x_source.py)、[锁定权重](../../work/scripts/dr_weights.py)和[依赖记录](environment.txt)提供复核依据。先估算完整新增与暂存，使用 setup 类有界执行。环境由 [dr_setup.sh](../../work/scripts/dr_setup.sh) 按项目现有 CPython 创建 venv，独立复制本机可用的 CUDA 软件栈。Pi3X 环节另在该环境安装 trimesh 5.2.5、plyfile 1.1.3。environment.txt 保留轮子校验码，路径按项目根改为相对形式，仅作清单。重用旧缓存的 Wan VAE 与上游指纹一致。独立下载的[车模](https://models.vinish.dev/realistic-cars/executive-sedan.glb)保留在 data/models/dr_mesh，示例生成本身无需车模。
- [运行环境](../../work/scripts/dr_env.sh)固定根目录及缓存，用离线模式。预检见本机 runs/dr_preflight，成功导入、运行 NVIDIA BF16、检查配置及输入。用独立环境的 Python 在 bounded_run 下执行 [dr_example.py](../../work/scripts/dr_example.py) 的 `--out runs/dr_161`。用 g3_train 环境的 Python 与 FFmpeg 执行 [dr_media.py](../../work/scripts/dr_media.py) 的 `runs/dr_161` 导出校验。保存的执行清单包括完整实参、提示词缓存哈希、各阶段显存分配与保留量、步数和帧计数。原版预计算入口没有记录这些测量，因此包装器只在调用前后采样。项目脚本、权重与产物清单哈希见[资源记录](resources.json)。
